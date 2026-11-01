# Layer1-50k odd correctness/NTP flips

本文件由固定 checkpoint 与预声明成员规则生成；上下文尾部最长 64 个字符。

## Aggregate summary

| group | N | target p full→sparse (mean) | max-other p full→sparse | margin full→sparse | residual mass full→sparse | entropy full→sparse |
|---|---:|---:|---:|---:|---:|---:|
| odd_c_nll_improved | 30 | 0.1897→0.1978 | 0.1726→0.2069 | +0.0844→-0.0479 | 0.6377→0.5953 | 2.5242→2.4372 |
| odd_d_nll_worsened | 28 | 0.2877→0.2595 | 0.3361→0.1955 | -0.1417→+0.2801 | 0.3762→0.5450 | 1.9068→2.2109 |
| control_c_median_gap | 8 | 0.4976→0.2679 | 0.3110→0.4970 | +0.4453→-0.5859 | 0.1914→0.2350 | 1.2767→1.3065 |
| control_d_median_gap | 8 | 0.2515→0.3077 | 0.3236→0.2624 | -0.2578→+0.1289 | 0.4249→0.4299 | 1.8665→1.8838 |

## odd_c_nll_improved

| row | context tail -> target | FULL top1 / target p / margin | SPARSE top1 / target p / margin | NTP gap |
|---:|---|---|---|---:|
| 24531 | `three-inch fool! I am no beast.↵↵GRUMIO:↵Am I but three inches? ` -> `w` | `w` / 0.1267 / +0.0312 | `t` / 0.1497 / +0.0000 | -0.1664 |
| 28065 | ` you rogues! you villains, when?↵It was the friar of orders grey` -> `,` | `,` / 0.2460 / +0.4375 | `\n` / 0.2755 / +0.0000 | -0.1136 |
| 24060 | `eather, a taller man than I will↵take cold. Holla, ho! Curtis.↵↵` -> `C` | `C` / 0.1531 / +0.0000 | `G` / 0.1708 / -0.0625 | -0.1093 |
| 24560 | `t.↵↵GRUMIO:↵Am I but three inches? why, thy horn is a foot; and↵` -> `s` | `s` / 0.0969 / +0.1562 | `b` / 0.1075 / +0.0000 | -0.1032 |
| 72740 | ` with old cramps,↵Fill all thy bones with aches, make thee roar↵` -> `T` | `T` / 0.1731 / +0.0625 | `A` / 0.1907 / +0.0000 | -0.0964 |
| 81186 | `.↵↵SEBASTIAN:↵Or docks, or mallows.↵↵GONZALO:↵And were the king ` -> `o` | `o` / 0.0997 / +0.0000 | `t` / 0.1085 / -0.1250 | -0.0843 |
| 47169 | `ed none, so long as I live.↵↵PETRUCHIO:↵Nay, I told you your son` -> `␠` | `␠` / 0.2783 / +0.0000 | `,` / 0.3022 / -0.1875 | -0.0823 |
| 1702 | `e boldness is mine own,↵That, being a stranger in this city here` -> `,` | `,` / 0.2172 / +0.0625 | `.` / 0.2322 / -0.1250 | -0.0666 |
| 20515 | ` be his wife,↵'Ay, by gogs-wouns,' quoth he; and swore so loud,↵` -> `T` | `T` / 0.1230 / +0.0938 | `A` / 0.1312 / -0.0938 | -0.0647 |
| 34056 | `our business in the city:↵If this be courtesy, sir, accept of it` -> `.` | `.` / 0.2826 / +0.1875 | `\n` / 0.2993 / +0.0000 | -0.0574 |
| 67820 | `atches stow'd;↵Who, with a charm join'd to their suffer'd labour` -> `,` | `,` / 0.2278 / +0.1250 | `\n` / 0.2397 / +0.0000 | -0.0509 |
| 56592 | `↵And not obedient to his honest will,↵What is she but a foul con` -> `t` | `t` / 0.2715 / +0.1250 | `s` / 0.2827 / +0.0000 | -0.0407 |
| 1699 | ` the boldness is mine own,↵That, being a stranger in this city h` -> `e` | `e` / 0.3223 / +0.1250 | `a` / 0.3346 / +0.0000 | -0.0373 |
| 43505 | ` appointed me to go to Saint↵Luke's, to bid the priest be ready ` -> `t` | `t` / 0.1338 / +0.1250 | `o` / 0.1383 / +0.0000 | -0.0327 |
| 78218 | `d lusty the grass looks! how green!↵↵ANTONIO:↵The ground indeed ` -> `i` | `i` / 0.1124 / +0.0625 | `t` / 0.1161 / -0.0312 | -0.0326 |
| 39493 | `be proud, our garments poor;↵For 'tis the mind that makes the bo` -> `d` | `d` / 0.1541 / +0.0000 | `y` / 0.1573 / -0.0625 | -0.0205 |
| 78987 | `w Dido!↵↵SEBASTIAN:↵What if he had said 'widower AEneas' too? Go` -> `o` | `o` / 0.4060 / +0.1250 | `,` / 0.4131 / +0.0000 | -0.0173 |
| 82674 | `y heavy?↵↵ANTONIO:↵Go sleep, and hear us.↵↵ALONSO:↵What, all so ` -> `s` | `s` / 0.0991 / +0.0625 | `d` / 0.1006 / +0.0000 | -0.0154 |
| 50144 | `my countenance in the town;↵And happily I have arrived at the la` -> `s` | `s` / 0.2382 / +0.0000 | `w` / 0.2418 / -0.0625 | -0.0150 |
| 48578 | `pearl and gold? I↵thank my good father, I am able to maintain it` -> `.` | `.` / 0.2952 / +0.1250 | `\n` / 0.2990 / +0.0000 | -0.0125 |
| 24302 | ` therefore fire, fire; cast↵on no water.↵↵CURTIS:↵Is she so hot ` -> `a` | `a` / 0.0991 / +0.0000 | `t` / 0.1004 / -0.0312 | -0.0124 |
| 43934 | `e sun that shines so bright.↵↵PETRUCHIO:↵Now, by my mother's son` -> `,` | `,` / 0.3326 / +0.1250 | `␠` / 0.3362 / +0.0000 | -0.0109 |
| 2199 | `:↵A mighty man of Pisa; by report↵I know him well: you are very ` -> `w` | `w` / 0.1253 / +0.0625 | `s` / 0.1265 / +0.0000 | -0.0098 |
| 51602 | `er trust me, if I be afeard.↵↵PETRUCHIO:↵You are very sensible, ` -> `a` | `a` / 0.1103 / +0.0000 | `t` / 0.1113 / -0.2812 | -0.0097 |
| 25140 | `er ready, the house↵trimmed, rushes strewed, cobwebs swept; the↵` -> `s` | `s` / 0.1127 / +0.0312 | `h` / 0.1137 / +0.0000 | -0.0087 |
| 75077 | `t thou attend me: thou dost here usurp↵The name thou owest not; ` -> `a` | `a` / 0.1118 / +0.0000 | `b` / 0.1127 / -0.0625 | -0.0078 |
| 55428 | `o such a silly pass!↵↵BIANCA:↵Fie! what a foolish duty call you ` -> `t` | `t` / 0.1241 / +0.1250 | `a` / 0.1244 / -0.0625 | -0.0025 |
| 12169 | `thus resolved: on Sunday next you know↵My daughter Katharina is ` -> `t` | `t` / 0.1441 / +0.0312 | `a` / 0.1444 / +0.0000 | -0.0024 |
| 65618 | `ove my dukedom.↵↵MIRANDA:↵Would I might↵But ever see that man!↵↵` -> `P` | `P` / 0.1936 / +0.1875 | `C` / 0.1941 / -0.2500 | -0.0024 |
| 12778 | `rbear; you grow too forward, sir:↵Have you so soon forgot the en` -> `t` | `t` / 0.2809 / +0.0625 | `d` / 0.2810 / +0.0000 | -0.0003 |

## odd_d_nll_worsened

| row | context tail -> target | FULL top1 / target p / margin | SPARSE top1 / target p / margin | NTP gap |
|---:|---|---|---|---:|
| 33650 | `im not, but I have heard of him;↵A merchant of incomparable weal` -> `t` | `␠` / 0.3338 / -0.3750 | `t` / 0.2168 / +0.1875 | +0.4315 |
| 35986 | `shall mine, before you touch the meat.↵↵KATHARINA:↵I thank you, ` -> `s` | `m` / 0.1572 / -0.1250 | `s` / 0.1129 / +0.0938 | +0.3315 |
| 41116 | `inted with a weighty cause↵Of love between your daughter and him` -> `s` | `␠` / 0.3521 / -0.1250 | `s` / 0.2558 / +0.0625 | +0.3196 |
| 55432 | `ch a silly pass!↵↵BIANCA:↵Fie! what a foolish duty call you this` -> `?` | `␠` / 0.4405 / +0.0000 | `?` / 0.3462 / +0.3750 | +0.2407 |
| 43886 | `at shines so bright.↵↵KATHARINA:↵I know it is the sun that shine` -> `s` | `␠` / 0.3545 / -0.1250 | `s` / 0.2953 / +0.5000 | +0.1826 |
| 38266 | `y master cut out the gown; but I did↵not bid him cut it to piece` -> `s` | `␠` / 0.4354 / +0.0000 | `s` / 0.3657 / +0.1250 | +0.1744 |
| 4528 | `e frown, I'll say she looks as clear↵As morning roses newly wash` -> `'` | `␠` / 0.3671 / -0.0625 | `'` / 0.3181 / +0.8125 | +0.1433 |
| 52817 | `lth to all that shot and miss'd.↵↵TRANIO:↵O, sir, Lucentio slipp` -> `'` | `e` / 0.3167 / -0.6250 | `'` / 0.2777 / +0.0000 | +0.1314 |
| 45155 | `lovely bed-fellow!↵↵PETRUCHIO:↵Why, how now, Kate! I hope thou a` -> `r` | `␠` / 0.2665 / -0.3750 | `r` / 0.2391 / +0.0625 | +0.1084 |
| 61493 | `e, Miranda. But how is it↵That this lives in thy mind? What sees` -> `t` | `␠` / 0.3541 / +0.0000 | `t` / 0.3194 / +0.1250 | +0.1031 |
| 36804 | `l, in that thou likest it not.↵↵KATHARINA:↵Love me or love me no` -> `t` | `␠` / 0.3602 / -0.0625 | `t` / 0.3324 / +0.1875 | +0.0804 |
| 77204 | `-↵↵SEBASTIAN:↵One: tell.↵↵GONZALO:↵When every grief is entertain` -> `'` | `␠` / 0.2486 / -0.1250 | `'` / 0.2302 / +0.4375 | +0.0767 |
| 59085 | `nsolent noisemaker!↵We are less afraid to be drowned than thou a` -> `r` | `␠` / 0.1960 / -0.0625 | `r` / 0.1843 / +0.1250 | +0.0613 |
| 64827 | `hurried us aboard a bark,↵Bore us some leagues to sea; where the` -> `y` | `␠` / 0.3417 / -0.2500 | `y` / 0.3216 / +0.1250 | +0.0607 |
| 24434 | `er tames man, woman and beast; for it↵hath tamed my old master a` -> `n` | `␠` / 0.2632 / +0.0000 | `n` / 0.2493 / +0.4375 | +0.0544 |
| 68258 | `et me remember thee what thou hast promised,↵Which is not yet pe` -> `r` | `n` / 0.4171 / -0.0625 | `r` / 0.3956 / +0.6250 | +0.0528 |
| 38296 | ` I did↵not bid him cut it to pieces: ergo, thou liest.↵↵Tailor:↵` -> `W` | `I` / 0.1414 / +0.0000 | `W` / 0.1345 / +0.0625 | +0.0503 |
| 26674 | `o? you must meet my master to↵countenance my mistress.↵↵GRUMIO:↵` -> `W` | `I` / 0.1051 / +0.0000 | `W` / 0.1007 / +0.0625 | +0.0419 |
| 59511 | `ards:↵This wide-chapp'd rascal--would thou mightst lie drowning↵` -> `T` | `A` / 0.1396 / -0.2188 | `T` / 0.1357 / +0.1562 | +0.0277 |
| 1701 | `he boldness is mine own,↵That, being a stranger in this city her` -> `e` | `␠` / 0.3302 / -0.3750 | `e` / 0.3231 / +0.6250 | +0.0217 |
| 22695 | `he feast, revel and domineer,↵Carouse full measure to her maiden` -> `h` | `␠` / 0.3385 / -0.0625 | `h` / 0.3318 / +0.4375 | +0.0199 |
| 18629 | `d you from your wife,↵And sent you hither so unlike yourself?↵↵P` -> `E` | `O` / 0.2978 / -0.0625 | `E` / 0.2921 / +0.0000 | +0.0194 |
| 22017 | `can.↵↵KATHARINA:↵Now, if you love me, stay.↵↵PETRUCHIO:↵Grumio, ` -> `m` | `s` / 0.1458 / -0.0312 | `m` / 0.1431 / +0.0000 | +0.0186 |
| 7653 | `be thou Dian, and let her be Kate;↵And then let Kate be chaste a` -> `n` | `␠` / 0.2905 / -0.1250 | `n` / 0.2860 / +0.3750 | +0.0158 |
| 4788 | ` I shall ask the banns and when be married.↵But here she comes; ` -> `a` | `t` / 0.1343 / -0.0312 | `a` / 0.1328 / +0.0312 | +0.0111 |
| 44919 | `, once more good day to thee.↵Sweet Kate, embrace her for her be` -> `a` | `␠` / 0.1623 / -0.4375 | `a` / 0.1607 / +0.5000 | +0.0104 |
| 78549 | `than stained with↵salt water.↵↵ANTONIO:↵If but one of his pocket` -> `s` | `␠` / 0.3703 / +0.0000 | `s` / 0.3696 / +1.1875 | +0.0018 |
| 49912 | `with a witness to deceive us all!↵↵VINCENTIO:↵Where is that damn` -> `e` | `a` / 0.3952 / -0.2500 | `e` / 0.3948 / +0.1250 | +0.0011 |
