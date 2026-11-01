#!/usr/bin/env python3
"""MSA Wiki structural provenance/link/lifecycle linter. Python standard library only."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any

META = re.compile(r"\A\s*# [^\n]+\n\s*<!-- msa-wiki-meta\n(\{.*?\})\n-->\s*", re.S)
CLAIM_ANCHOR = re.compile(r"<!-- claim:([A-Za-z0-9_-]+) -->")
WIKILINK = re.compile(r"\[\[([A-Za-z0-9_-]+)\]\]")
MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
LOG_LINE = re.compile(r"^## \[(\d{4}-\d{2}-\d{2})\] (ingest|update|supersede|lint|retract) \| ([\w-]+)(?: \| .+)?$")
VALID_LEVELS = {"DOCUMENT_REPORTED","GIT_VERIFIED","HASH_VERIFIED","RECOMPUTED_FROM_LOG","REPRODUCED_RUN","LEARNER_INDEPENDENT","PROMPTED_RECONSTRUCTION","UNTESTED"}
VALID_STATES = {"active","proposed","disputed","superseded"}
VALID_KINDS = {"concept","mechanism","experiment","decision","failure","source_index"}
VALID_SOURCE_TYPES = {"repo","external","redacted_report"}

@dataclass
class Issue:
    code: str
    path: str
    message: str
    def json(self) -> dict[str,str]:
        return {"code":self.code,"path":self.path,"message":self.message}

class Auditor:
    def __init__(self,root: pathlib.Path, source_root: pathlib.Path):
        self.root=root.resolve()
        self.source_root=source_root.resolve()
        self.issues:list[Issue]=[]
        self.pages:dict[str,tuple[pathlib.Path,dict[str,Any],str]]={}
        self.claims:dict[str,tuple[str,dict[str,Any]]]={}
    def err(self,code:str,path:pathlib.Path|str,message:str)->None:
        self.issues.append(Issue(code,str(path),message))
    def valid_date(self,raw:Any,path:pathlib.Path)->None:
        try:
            d=dt.date.fromisoformat(raw)
            if d.isoformat()!=raw:raise ValueError("not ISO canonical")
        except (TypeError,ValueError):
            self.err("INVALID_DATE",path,f"invalid ISO date: {raw!r}")
    def local_path(self,rel:Any,origin:pathlib.Path)->pathlib.Path|None:
        if not isinstance(rel,str) or not rel or "\\" in rel or rel.startswith("/") or "://" in rel:
            self.err("BAD_LOCAL_PATH",origin,f"invalid local path: {rel!r}");return None
        path=self.source_root.joinpath(rel).resolve()
        if not path.is_relative_to(self.source_root):
            self.err("SOURCE_ESCAPE",origin,f"path escapes source root: {rel!r}");return None
        if not path.is_file():self.err("SOURCE_MISSING",origin,f"missing source: {rel!r}")
        return path
    def check_page(self,path:pathlib.Path)->None:
        s=path.read_text(encoding="utf-8")
        m=META.match(s)
        if not m:
            self.err("NO_META",path,"missing exact header and JSON metadata comment");return
        try:meta=json.loads(m.group(1))
        except json.JSONDecodeError as e:
            self.err("BAD_JSON",path,str(e));return
        if not isinstance(meta,dict):
            self.err("BAD_META",path,"metadata must be JSON object");return
        required={"page_id","kind","status","summary","updated","sources","claims"}
        if missing:=required-set(meta):self.err("REQUIRED_FIELD",path,",".join(sorted(missing)))
        pid=meta.get("page_id")
        if not isinstance(pid,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{2,50}",pid):
            self.err("BAD_PAGE_ID",path,str(pid));return
        if pid in self.pages:self.err("DUPLICATE_PAGE_ID",path,f"duplicated page {pid}")
        else:self.pages[pid]=(path,meta,s)
        if meta.get("kind") not in VALID_KINDS:self.err("BAD_KIND",path,str(meta.get("kind")))
        if meta.get("status") not in VALID_STATES:self.err("BAD_STATUS",path,str(meta.get("status")))
        if not isinstance(meta.get("summary"),str) or not meta["summary"].strip():
            self.err("BAD_SUMMARY",path,"empty summary")
        self.valid_date(meta.get("updated"),path)
        sources=meta.get("sources")
        if not isinstance(sources,list):
            self.err("BAD_SOURCES",path,"sources must be list");sources=[]
        source_ids=set()
        for src in sources:
            if not isinstance(src,dict):self.err("BAD_SOURCE",path,str(src));continue
            sid=src.get("id")
            if not isinstance(sid,str) or not sid:self.err("BAD_SOURCE_ID",path,str(sid));continue
            if sid in source_ids:self.err("DUPLICATE_SOURCE_ID",path,sid)
            source_ids.add(sid)
            kind=src.get("kind")
            if kind not in VALID_SOURCE_TYPES:self.err("PRIVATE_OR_BAD_SOURCE",path,f"source {sid}: {kind!r} not public-safe kind")
            rev=src.get("revision")
            if not isinstance(rev,str) or not re.fullmatch(r"[a-fA-F0-9]{40}",rev):
                self.err("UNPINNED_SOURCE",path,f"source {sid} needs 40-hex revision")
            loc=src.get("locator")
            if not isinstance(loc,str) or not loc.strip():self.err("MISSING_LOCATOR",path,sid)
            if kind in {"repo","redacted_report"}:self.local_path(src.get("path"),path)
            if kind=="external" and (not isinstance(src.get("url"),str) or not src["url"].startswith("https://")):
                self.err("BAD_EXTERNAL_URL",path,sid)
        claims=meta.get("claims")
        if not isinstance(claims,list):
            self.err("BAD_CLAIMS",path,"claims must be list");claims=[]
        anchors=CLAIM_ANCHOR.findall(s[m.end():])
        for claim in claims:
            if not isinstance(claim,dict):self.err("BAD_CLAIM",path,str(claim));continue
            cid=claim.get("id")
            if not isinstance(cid,str) or not re.fullmatch(r"[A-Za-z][\w-]+",cid):
                self.err("BAD_CLAIM_ID",path,str(cid));continue
            if cid in self.claims:self.err("DUPLICATE_CLAIM_ID",path,cid)
            else:self.claims[cid]=(pid,claim)
            if anchors.count(cid)!=1:self.err("CLAIM_ANCHOR",path,f"claim {cid} has {anchors.count(cid)} body anchors; expected 1")
            if not isinstance(claim.get("text"),str) or not claim["text"].strip():
                self.err("EMPTY_CLAIM",path,cid)
            refs=claim.get("sources")
            if not isinstance(refs,list) or not refs:self.err("CLAIM_UNSOURCED",path,cid)
            else:
                for ref in refs:
                    if ref not in source_ids:self.err("UNKNOWN_SOURCE_ID",path,f"claim {cid}: {ref!r}")
            if claim.get("level") not in VALID_LEVELS:self.err("BAD_EVIDENCE_LEVEL",path,cid)
            if not isinstance(claim.get("limits"),str) or not claim["limits"].strip():
                self.err("MISSING_LIMITS",path,cid)
            supers=claim.get("supersedes",[])
            if not isinstance(supers,list):self.err("BAD_SUPERSEDES",path,cid)
        for cid in anchors:
            if cid not in {cl.get("id") for cl in claims if isinstance(cl,dict)}:
                self.err("UNKNOWN_CLAIM_ANCHOR",path,cid)
    def check_index(self)->None:
        path=self.root/"wiki/index.md"
        if not path.is_file():self.err("NO_INDEX",path,"wiki/index.md absent");return
        raw=path.read_text(encoding="utf-8")
        refs=[]
        for _,link in MD_LINK.findall(raw):
            if not link.startswith("pages/"):continue
            refs.append(link)
            dest=(path.parent/link).resolve()
            if not dest.is_relative_to(self.root/"wiki") or not dest.is_file():
                self.err("INDEX_BROKEN",path,link)
        expected={p.relative_to(self.root/"wiki").as_posix() for p,m,_ in self.pages.values() if m.get("status")=="active"}
        if set(refs)!=expected:self.err("INDEX_COVERAGE",path,f"missing {sorted(expected-set(refs))}; extra {sorted(set(refs)-expected)}")
        for ref in set(refs):
            if refs.count(ref)>1:self.err("INDEX_DUPLICATE",path,ref)
    def check_log(self)->None:
        path=self.root/"wiki/log.md"
        if not path.is_file():self.err("NO_LOG",path,"wiki/log.md absent");return
        entries=[]
        for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
            if line.startswith("## ["):
                m=LOG_LINE.fullmatch(line)
                if not m:self.err("BAD_LOG_ENTRY",path,f"line {n}: {line}");continue
                self.valid_date(m.group(1),path)
                entries.append((m.group(1),m.group(2),m.group(3)))
        if [d for d,_,_ in entries]!=sorted(d for d,_,_ in entries):
            self.err("LOG_NOT_CHRONOLOGICAL",path,"entries must be oldest-first")
        for pid,(p,meta,s) in self.pages.items():
            if meta.get("status")=="active" and not any(a=="ingest" and target==pid for _,a,target in entries):
                self.err("MISSING_INGEST_EVENT",path,pid)
    def check_graph(self)->None:
        for pid,(path,meta,s) in self.pages.items():
            body=s[META.match(s).end():]
            for other in WIKILINK.findall(body):
                if other not in self.pages:self.err("BROKEN_WIKILINK",path,f"{pid} -> {other}")
        for cid,(pid,claim) in self.claims.items():
            supers=claim.get("supersedes",[])
            if not isinstance(supers,list):continue
            for old in supers:
                if old==cid:self.err("SUPERSEDES_SELF",self.pages[pid][0],cid)
                if old not in self.claims:self.err("UNKNOWN_SUPERSEDED",self.pages[pid][0],f"{cid} -> {old}")
                elif self.claims[old][1].get("status","active")!="superseded":
                    self.err("SUPERSEDED_STILL_ACTIVE",self.pages[pid][0],f"{cid} -> {old}: predecessor must be superseded")
        for cid,(pid,claim) in self.claims.items():
            if claim.get("status","active")=="superseded" and not any(cid in other.get("supersedes",[]) for _,other in self.claims.values() if isinstance(other.get("supersedes",[]),list)):
                self.err("ORPHAN_SUPERSEDED",self.pages[pid][0],cid)
    def run(self)->list[Issue]:
        directory=self.root/"wiki/pages"
        if not directory.is_dir():self.err("NO_PAGES",directory,"wiki/pages absent")
        else:
            pages=sorted(directory.rglob("*.md"))
            if not pages:self.err("EMPTY_WIKI",directory,"no pages")
            for page in pages:self.check_page(page)
        self.check_index();self.check_log();self.check_graph()
        return self.issues

def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=pathlib.Path,required=True,help="workspace containing wiki/ and raw/")
    parser.add_argument("--source-root",type=pathlib.Path,help="where pinned repo source paths resolve (default root)")
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args(argv)
    auditor=Auditor(args.root,args.source_root or args.root)
    results=auditor.run()
    if args.json:
        print(json.dumps({"status":"FAIL" if results else "PASS","pages":len(auditor.pages),"claims":len(auditor.claims),"errors":[i.json() for i in results]},ensure_ascii=False,indent=2))
    else:
        print(f"{'FAIL' if results else 'PASS'} pages={len(auditor.pages)} claims={len(auditor.claims)} errors={len(results)}")
        for i in results:print(f"{i.code}: {i.path} :: {i.message}")
    return 1 if results else 0

if __name__=="__main__":sys.exit(main())
