# research-sketches

When I read a paper and end up with a question it doesn't answer, I build a small simulation to poke at it. These are those simulations. None of them are full reproductions, and each folder says what I left out.

| Folder | Question | Paper |
|---|---|---|
| [drone-fl-energy](drone-fl-energy/) | When a drone's energy plan meets a changing signal | Yao, Cal, Sun, IEEE IoT Journal 2025 |
| [deadline-scheduling](deadline-scheduling/) | Deadline-first scheduling: is it the order or the dropping? | Anjum, Agbaje, Hounsinou, Guizani, Olufowobi (D-NDNoT), IEEE IoT Journal 2024 |
| [curriculum-probe-noise](curriculum-probe-noise/) | How many test problems does a GRPO curriculum need? | Pant, Tonmoy, Fu, arXiv 2610.39056 |
| [qkd-uav-gateways](qkd-uav-gateways/) | How many ground stations can one quantum-key drone serve? | Le, Tran, Mengel, arXiv 2611.14461 |
| [xor-puf-attack](xor-puf-attack/) | How much data does it take to break an XOR PUF? | Li, Mursi, Aseeri, Alkatheiri, Zhuang, IJCNC 2022; Li, Zhuang, arXiv 2409.17902 |
| [random-state-entropy](random-state-entropy/) | How fast does the average relative entropy settle down? | Wei, J. Phys. A 2026 |
| [swarm-nest-queue](swarm-nest-queue/) | Predicting traffic jams at a robot swarm's nest | Gonzalez, Lu, IEEE IRCE 2025 |
| [prequant-artifacts](prequant-artifacts/) | Fixing blocky artifacts in compressed scientific data | Jiao et al., IEEE IPDPS 2026 |
| [drone-dummy-attacks](drone-dummy-attacks/) | Can a server still find you among drone-made fake locations? | Kadali, Lim, Newaz, Chae, Lee (SkyDummy), IEEE MASS 2024 |
| [secure-msg-recovery](secure-msg-recovery/) | Is that message lost, or just late? | Gutierrez Carballo, Shin, Gomaa, ICSOFT 2026 |
| [topo-descriptor-cost](topo-descriptor-cost/) | How slow are topology features for a vision transformer? | Gu, Li, Meng, Zheng, Tang, Fu, Chen (TRiST), arXiv 2611.07431 |
| [bootstrapped-shaping](bootstrapped-shaping/) | Why does bootstrapped reward shaping speed things up? | Adamczyk, Makarenko, Tiomkin, Kulkarni, AAAI 2025 |
| [fl-fence-attacks](fl-fence-attacks/) | Getting past an outlier filter in federated learning | Olapojoye, Salman, Baza, Alshehri (FedECPA), Sensors 2025 |
| [authz-gate-cost](authz-gate-cost/) | What does a permission check cost a smart-home assistant? | Zaman, Gyawali, Popoviciu, Jiang, Huang, Chataut, arXiv 2612.12274 |
| [tile-line-concentrations](tile-line-concentrations/) | What if your DNA tile concentrations are a bit off? | Bajaj, Fu, Schweller, arXiv 2612.01022 |
| [zo-layer-choice](zo-layer-choice/) | Is one layer enough when you train without gradients? | Yu, Wang, Wang, Almalky, Zuo, Niu, Lin, Rakin, Fan, Yang, arXiv 2606.05516 |
| [ts-known-mechanism](ts-known-mechanism/) | Does the most accurate forecaster understand the cause? | Li Zhang, SDM 2025 Blue Sky, arXiv 2503.14869 |
| [vlm-nav-latency](vlm-nav-latency/) | Slow robot navigator: is delay or update rate worse? | C. Y. Wang, MS thesis (UTRGV, 2026), and Wang et al., ICMLA 2026 |
| [parallel-budget-search](parallel-budget-search/) | Guessing an iteration budget with parallel processors | Bin Fu, arXiv 2607.28902 |
| [void-stepcycle-kinetics](void-stepcycle-kinetics/) | Same outcomes, different odds in simulated chemistry | Luchsinger, Massie, Schweller, Tomai, Wylie, LNCS 2025 |
| [ts-hash-binarize](ts-hash-binarize/) | What do you lose turning a time series into bits? | Perez, Garcia, Berry, Song, Gao, arXiv 2509.19625 |

Everything runs on a normal laptop with Python. The install line is in each folder.
