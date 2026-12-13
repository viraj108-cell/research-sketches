# research-sketches

Small simulations and measurements, each built around one question raised by a recent research paper. Each folder has its own README with the question, the model, results, limits, and how to run it.

| Project | Question | Paper it builds on |
|---|---|---|
| [drone-fl-energy](drone-fl-energy/) | What happens to an energy-optimal drone federated learning plan when the channel changes during upload? | Yao, Cal, Sun, IEEE IoT Journal 2025 |
| [deadline-scheduling](deadline-scheduling/) | For deadline-sensitive IoT traffic, how much of the benefit of deadline-first scheduling comes from ordering, and how much from dropping packets that are already late? | Anjum, Agbaje, Hounsinou, Guizani, Olufowobi (D-NDNoT), IEEE IoT Journal 2024 |
| [curriculum-probe-noise](curriculum-probe-noise/) | How does probe noise affect a closed-loop GRPO curriculum controller, and how few probe samples could it use? | Pant, Tonmoy, Fu, arXiv 2610.39056 |
| [qkd-uav-gateways](qkd-uav-gateways/) | When one QKD-equipped UAV must run a fresh finite-key exchange with each gateway, how many gateways fit a deadline, and what do retries cost in authentication key? | Le, Tran, Mengel, arXiv 2611.14461 |
| [xor-puf-attack](xor-puf-attack/) | How many challenge-response pairs does a modeling attack need when XOR PUF components see different challenges, and how does that grow with the number of components? | Li, Mursi, Aseeri, Alkatheiri, Zhuang, IJCNC 2022; Li, Zhuang, arXiv 2409.17902 |
| [random-state-entropy](random-state-entropy/) | How fast does the average relative entropy between random quantum states approach its large-dimension limit? | Wei, J. Phys. A 2026 |
| [swarm-nest-queue](swarm-nest-queue/) | Can a simple queueing model fitted on small swarms predict congestion at a foraging swarm's collection zone? | Gonzalez, Lu, IEEE IRCE 2025 |
| [prequant-artifacts](prequant-artifacts/) | What does correcting pre-quantization staircase artifacts cost, stage by stage, and what happens to the error bound? | Jiao et al., IEEE IPDPS 2026 |
| [drone-dummy-attacks](drone-dummy-attacks/) | Do drone-assisted dummy locations hold up against a server that links queries over time? | Kadali, Lim, Newaz, Chae, Lee (SkyDummy), IEEE MASS 2024 |
| [secure-msg-recovery](secure-msg-recovery/) | When a secure message connector recovers from tampered, dropped, duplicated, and reordered messages, does it pick out exactly the messages that need recovery, and what does that depend on? | Gutierrez Carballo, Shin, Gomaa, ICSOFT 2026 |
| [topo-descriptor-cost](topo-descriptor-cost/) | For a topology-aware vision transformer, what does computing per-token persistent homology descriptors cost for one image, and which shortcuts keep the descriptors close? | Gu, Li, Meng, Zheng, Tang, Fu, Chen (TRiST), arXiv 2611.07431 |
| [bootstrapped-shaping](bootstrapped-shaping/) | Where does the speedup from bootstrapped reward shaping come from, and why can the shaping scale go well past the proven range in a gridworld? | Adamczyk, Makarenko, Tiomkin, Kulkarni, AAAI 2025 |
| [fl-fence-attacks](fl-fence-attacks/) | How much harm can a poisoning client do while staying near FedECPA-style outlier fences, and how much honest information do the fences discard when data is uneven? | Olapojoye, Salman, Baza, Alshehri (FedECPA), Sensors 2025 |
| [authz-gate-cost](authz-gate-cost/) | What does an execution-time authorization gate for LLM smart-home assistants cost on its own, and how should it behave when its policy store is unreachable? | Zaman, Gyawali, Popoviciu, Jiang, Huang, Chataut, arXiv 2612.12274 |
| [tile-line-concentrations](tile-line-concentrations/) | How far can concentration errors move the expected length of the one-pad probabilistic tile line (the open question in Section 7)? | Bajaj, Fu, Schweller, arXiv 2612.01022 |
| [zo-layer-choice](zo-layer-choice/) | Does zeroth-order fine-tuning of a single layer beat tuning the whole model in a small network, and does it forget less? | Yu, Wang, Wang, Almalky, Zuo, Niu, Lin, Rakin, Fan, Yang, arXiv 2606.05516 |
| [ts-known-mechanism](ts-known-mechanism/) | Does the forecaster with the lowest error also respond correctly when the cause changes, in telemetry with a known mechanism? | Li Zhang, SDM 2025 Blue Sky, arXiv 2503.14869 |
| [vlm-nav-latency](vlm-nav-latency/) | How do command delay and query interval each affect a slow navigator steering a fast controller? | C. Y. Wang, MS thesis (UTRGV, 2026), and Wang et al., ICMLA 2026 |
| [parallel-budget-search](parallel-budget-search/) | How does a parallel iteration-budget guarantee look in running time, and what schedule fits processors of unequal speed? | Bin Fu, arXiv 2607.28902 |
| [void-stepcycle-kinetics](void-stepcycle-kinetics/) | Does a (3, 1) void step-cycle simulation of a CRN keep the original's probabilities, or only its reachable outcomes? | Luchsinger, Massie, Schweller, Tomai, Wylie, LNCS 2025 |
| [ts-hash-binarize](ts-hash-binarize/) | What does sign binarization cost a vMF-trained time series hash, and what does the kappa downscaling change? | Perez, Garcia, Berry, Song, Gao, arXiv 2509.19625 |

Everything here runs on a regular laptop with Python, NumPy, SciPy, and Matplotlib (plus scikit-learn, cripser, aeon or autograd where a folder says so).

Built with AI assistance. For each project I chose the question, reviewed the code, and checked the results.
