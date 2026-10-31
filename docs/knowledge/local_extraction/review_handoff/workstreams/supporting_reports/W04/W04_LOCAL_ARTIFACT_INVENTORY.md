# W04 本地资产清单

所有行均来自 W09 catalog 指向的本地文件；checkpoint 未加载。

| Run | config hash | metrics rows | logged range | doc endpoint | final ckpt | status |
|---|---|---:|---|---:|---|---|
| R0 | `c493608fc05d4aba743a17828ce747a8939962ab77792d6aa8860b73f27db804` | 1389 | 100–138900 | 138900 | YES | MATCH |
| R1 | `8fc79b06119fc7709625094e46ae13340aeae1f3bea21decc74fe9e02912b9d5` | 10 | 1–10 | 10 | YES | MATCH |
| R2 | `15c6da84b6378bb553d999a715b49f0d111a56d68825c155fe10680f658040bd` | 845 | 100–84500 | 84509 | YES | MATCH |
| R3 | `bf5e2f7d729e32412c29167a8283489df40dbd5d82fd0db1f28d23e7f2662864` | 12277 | 20–245540 | 245550 | YES | MATCH |
| R4-pre | `7224dd573dc077e67257e1e759b91c9a4ee2e681aed28dc87840b03165e3f143` | 1013 | 20–20260 | 20273 | YES | MATCH |
| R4 | `f7453f6c7e82683873f10eb833bbf5ac58ad8bb2907a1974da6ba83d0b004a77` | 10905 | 20–218100 | 218111 | YES | MATCH |
| R5 | `da4c0b0a228d94cebd328f068cb58d737212c99c7d9462fe5e93a515c5431275` | 3682 | 218120–291740 | 291740 | NO | NO_DOC_EXPECTED_HASH |
| R6 | `8d48e3b56ec1e521c7039963c3bb8eaae8f07b378a974701ab35780d48e4a29e` | 3954 | 20–79080 | 79084 | YES | NO_DOC_EXPECTED_HASH |
| R7 | `b787c6d2955552157f9597950bd583ff283ee0101e695ec71e90e2956dc44a3e` | 4080 | 20–81600 | 81600 | YES | NO_DOC_EXPECTED_HASH |
| R8 | `6e2c779d1f2738c5c0dbd0a2f3d00b152aa5588baec1ede4a25b242e599b0dc9` | 18900 | 20–378000 | 378000 | YES | SOURCE_CONFIG_VS_RUN_SNAPSHOT_CONFLICT |

## 端点边界

R2/R3/R4-pre/R4/R6 的 JSONL 最后记录步早于文档报告的安全停止步，因为日志按 cadence 写入；本轮不加载 final checkpoint。R5 没有 final checkpoint，最后定期 checkpoint 为 290000，JSONL 到 291740；退出原因仍未观察。
