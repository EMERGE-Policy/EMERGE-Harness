/*
 * Emerge-Harness (Skill4Harness) Project Page Configuration
 * - 文本和表格单元格支持 **加粗**、__下划线__ 和 `行内代码`。长文本用 \n\n 分段。
 * - arXiv 上线后只需填写 links.paper 和底部 citation.bibtex。
 */
window.PAPER_CONTENT = {
  project: {
    name: "Emerge-Harness:",
    subtitle: "Harnessing Skill-Specialized VLA for Robot Use Agent System",
    description: "Emerge-Harness introduces Skill4Harness, a Robot Use Agent (RUA) framework connecting skill-level data construction, skill-specialized LoRA VLA execution, and rollout-based policy adaptation.",
    logo: "assets/images/emerge-logo.png", // 标题左侧项目 Logo
    // 作者不标单位号，仅保留共一 * / 通讯 † 等标记
    authors: [
      { name: "Peixuan Song", mark: "*", url: "" },
      { name: "Qingchi Yu", mark: "*", url: "" },
      { name: "Yezhen Wang", mark: "*", url: "" },
      { name: "Ruping Chen", mark: "", url: "" },
      { name: "Samith Va", mark: "", url: "" },
      { name: "He Yin", mark: "", url: "" },
      { name: "Bin Qian", mark: "", url: "", lineBreak: true },
      { name: "Fan Du", mark: "", url: "" },
      { name: "Xinrun Xu", mark: "", url: "" },
      { name: "Zhe Li", mark: "", url: "" },
      { name: "Zhirui Fang", mark: "†", url: "" },
      { name: "Ziwei Wang", mark: "", url: "" },
      { name: "Weijian Deng", mark: "", url: "" },
      { name: "Xiu Li", mark: "✉", url: "" }
    ],
    affiliations: [],
    authorNote: "* Equal contribution    † Project Leader    ✉ Corresponding author",
    // 校徽 / 机构 Logo（按不同徽章比例做了视觉等重微调）
    institutionLogos: [
      { src: "assets/logos/01_tsinghua_university.png", alt: "Tsinghua University", height: "66px", url: "" },
      { src: "assets/logos/02_huazhong_university_of_science_and_technology.png", alt: "Huazhong University of Science and Technology", height: "61px", url: "" },
      { src: "assets/logos/03_southern_university_of_science_and_technology.png", alt: "Southern University of Science and Technology", height: "66px", url: "" },
      { src: "assets/logos/04_nanyang_technological_university.png", alt: "Nanyang Technological University", height: "69px", url: "" }
    ],
    draftNote: ""
  },

  links: {
    paper: "https://arxiv.org/pdf/2612.22178",
    model: "https://huggingface.co/THU-SIGS-EILAB/Emerge-Harness",
    code: "https://github.com/EMERGE-Policy/EMERGE-Harness",
    lab: "https://thusigsiclab.github.io/thu.github.io/"
  },

  demos: {
    groups: [
      { category: "Real-world", title: "Real-Robot Demonstrations", layout: "two-col" },
      { category: "RoboDojo", title: "RoboDojo Bimanual Manipulation", layout: "grid", aspect: "4x3" },
      { category: "LIBERO", title: "LIBERO Demonstrations", layout: "grid", aspect: "square" },
      { category: "LIBERO-Plus", title: "LIBERO-Plus Perturbation Rollouts", layout: "grid", aspect: "square" }
    ],
    items: [
      {
        title: "8-Stage Long-Horizon Household Task (**96% SR**)",
        category: "Real-world",
        src: "assets/videos/8-stage-2x.mp4",
        poster: "assets/images/8-stage-poster.jpg"
      },
      {
        title: "4-Stage Sequential Precision Tube Insertion (**82% SR**)",
        category: "Real-world",
        src: "assets/videos/4-stage-2x.mp4",
        poster: "assets/images/4-stage-poster.jpg"
      },
      {
        title: "RoboDojo · Align Blocks",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_align_blocks.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Cover Blocks",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_cover_blocks.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Fold Clothes",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_fold_clothes.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Make Kong",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_make_kong.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Press by Number",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_press_by_number.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Put Bottles into Dustbin",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_put_bottles_into_dustbin.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Stack Blocks",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_stack_blocks.mp4",
        poster: ""
      },
      {
        title: "RoboDojo · Stack Bowls",
        category: "RoboDojo",
        src: "assets/videos/RoboDojo_stack_bowls.mp4",
        poster: ""
      },
      {
        title: "LIBERO Demonstration 1",
        category: "LIBERO",
        src: "assets/videos/LIBERO_1.mp4",
        poster: ""
      },
      {
        title: "LIBERO Demonstration 2",
        category: "LIBERO",
        src: "assets/videos/LIBERO_2.mp4",
        poster: ""
      },
      {
        title: "LIBERO Demonstration 3",
        category: "LIBERO",
        src: "assets/videos/LIBERO_3.mp4",
        poster: ""
      },
      {
        title: "LIBERO Demonstration 4",
        category: "LIBERO",
        src: "assets/videos/LIBERO_4.mp4",
        poster: ""
      },
      {
        title: "LIBERO-Plus · Background Textures",
        category: "LIBERO-Plus",
        src: "assets/videos/LIBERO_plus_background_textures.mp4",
        poster: ""
      },
      {
        title: "LIBERO-Plus · Camera Viewpoints",
        category: "LIBERO-Plus",
        src: "assets/videos/LIBERO_plus_camera_viewpoints.mp4",
        poster: ""
      },
      {
        title: "LIBERO-Plus · Light Conditions",
        category: "LIBERO-Plus",
        src: "assets/videos/LIBERO_plus_light_conditions.mp4",
        poster: ""
      },
      {
        title: "LIBERO-Plus · Objects Layout",
        category: "LIBERO-Plus",
        src: "assets/videos/LIBERO_plus_objects_layout.mp4",
        poster: ""
      }
    ]
  },

  overview: {
    figure: {
      src: "assets/images/Emerge_Harness_teaser.jpg",
      alt: "Emerge-Harness overview teaser",
      caption: "**Emerge-Harness at a Glance.** Closing the loop from skill-segmented data (**33K+ segments** across LIBERO and RoboDojo) to agent-guided LoRA execution and rollout adaptation—reaching **93.5%** on LIBERO-Plus and **96%** on eight-stage real-robot manipulation (vs. **87%** for π₀.₅)."
    },
    abstract: "Vision-Language-Action (VLA) models trained on task demonstrations do not explicitly expose individual manipulation skills, making these skills difficult to organize, invoke, and improve selectively. We propose **Skill4Harness**, a Robot Use Agent (RUA) framework that connects skill-level data organization, policy invocation, and targeted adaptation.\n\nTo this end, we segment task-level demonstrations into manipulation phases with temporal boundaries, skill labels, and local instructions, and use these segments to train skill-specific LoRA experts on a shared VLA backbone. During execution, a task-level agent decomposes the goal and invokes the appropriate expert through a structured harness, while each expert executes the local manipulation. To improve skills over time, we collect skill-level trajectory segments during agent rollouts, retain successful segments, and combine them with demonstrations to fine-tune the corresponding experts. By aligning demonstration annotation, expert training, agent invocation, and policy adaptation at the skill level, **Skill4Harness** supports agent-guided skill composition and iterative improvement across simulation and real-robot environments.",
    contributions: [
      {
        title: "Skill-Oriented Data Engine.",
        text: "Reorganizes single-arm and dual-arm demonstrations—as well as deployment rollouts—into temporally bounded skill segments with local instructions and active-arm supervision."
      },
      {
        title: "Skill-Specialized VLA Harnesses.",
        text: "Trains lightweight skill-specific LoRA experts on a shared VLA backbone as callable harnesses, decoupling high-level agent planning from focused local manipulation."
      },
      {
        title: "Rollout-Based Targeted Adaptation.",
        text: "Filters deployment rollouts via VLM quality review to selectively fine-tune individual skill LoRA adapters while keeping the shared VLA backbone frozen."
      }
    ]
  },

  method: {
    intro: "**Skill4Harness** aligns demonstration supervision, agent invocation, and rollout-driven updates through a shared skill vocabulary across three stages.",
    figure: {
      src: "assets/images/fig1-overview.png",
      alt: "Architecture of the Skill4Harness framework",
      caption: "**The Skill4Harness Architecture.** End-to-end system flow showing how demonstrations are segmented into per-skill LoRA experts, routed by the MLLM agent through a structured harness at runtime, and selectively refined via VLM-reviewed rollouts with the shared VLA backbone frozen."
    },
    details: [
      {
        title: "1. Skill-Level Data & LoRA Experts",
        text: "We segment task demonstrations into temporally bounded skill phases with concise local instructions. For bimanual tasks, each segment is labeled with its active arm (`left`, `right`, or `both`) so supervision applies only to active channels. Freezing the shared VLA backbone, we train an independent LoRA expert for each skill.",
        figure: {
          src: "assets/images/fig2-data-construction.png",
          alt: "Skill segment distributions on LIBERO and RoboDojo",
          caption: "**Skill-Level Data Construction.** Skill segment distributions across LIBERO (40 tasks, 4,650 segments) and bimanual RoboDojo (35 tasks, 28,436 segments)."
        }
      },
      {
        title: "2. Agent-Harness Execution",
        text: "At deployment time, an MLLM agent plans over observations and execution feedback, issuing structured skill requests (skill ID, local instruction, and step budget). The policy harness routes each request to the matching LoRA expert for closed-loop control, keeping high-latency VLM calls outside the low-level action loop."
      },
      {
        title: "3. Rollout-Based Skill Adaptation",
        text: "A driver-level collector records observations and actions during deployment rollouts. Candidate skill segments pass rule-based checks and off-line VLM quality review—verifying both completion and clean motion—before augmenting the corresponding skill dataset to update its LoRA expert with the shared backbone fixed.",
        figure: {
          src: "assets/images/figs2-vlm-review.png",
          alt: "VLM review of rollout-collected skill candidates",
          caption: "**VLM Quality Review of Rollout Candidates.** Both pick rollouts lift the black bowl, but the lower candidate is rejected for tipping the adjacent plate—ensuring only clean executions enter skill adaptation."
        }
      }
    ]
  },

  results: {
    intro: "We evaluate **Skill4Harness** on standard manipulation (**LIBERO**), seven out-of-distribution perturbations (**LIBERO-Plus**), bimanual tasks (**RoboDojo**), and execution efficiency. **Bold** and __underline__ denote the best and second-best results.",
    figure: { src: "", alt: "", caption: "" },
    benchmarks: [
      {
        name: "LIBERO & LIBERO-Plus Perturbation Robustness",
        headers: ["Method", "Original", "Robot State", "Language", "Layout", "Background", "Sensor", "Camera", "Light", "Overall"],
        rows: [
          { name: "OpenVLA", values: ["76.5", "3.5", "23.0", "28.5", "34.8", "15.2", "0.8", "8.1", "15.6"] },
          { name: "π₀", values: ["94.2", "61.0", "63.5", "76.4", "79.0", "80.1", "61.0", "85.0", "53.6"] },
          { name: "OpenVLA-OFT", values: ["97.1", "21.7", "81.0", "68.7", "91.0", "78.6", "55.6", "92.7", "67.9"] },
          { name: "π₀.₅", values: ["96.8", "75.4", "85.6", "85.7", "94.6", "89.7", "75.4", "96.9", "85.7"] },
          { name: "Fast-WAM", values: ["97.6", "44.5", "68.9", "60.7", "53.7", "37.7", "16.4", "78.2", "51.5"] },
          { name: "Cosmos-Policy", values: ["98.5", "63.3", "81.7", "82.2", "88.9", "**92.7**", "75.8", "96.5", "82.2"] },
          { name: "StarVLA-α", values: ["97.8", "64.3", "86.2", "79.1", "**98.1**", "80.2", "52.5", "**97.8**", "79.7"] },
          { name: "AtomicVLA", values: ["97.8", "—", "—", "—", "—", "—", "—", "—", "—"] },
          { name: "HarnessVLA", values: ["96.0", "—", "—", "—", "—", "—", "—", "—", "—"] },
          { name: "RoboHarness", values: ["__98.7__", "__90.4__", "**97.0**", "86.8", "__97.1__", "90.3", "**87.6**", "__97.4__", "__91.9__"] },
          { name: "EMERGE-Policy", values: ["**98.8**", "87.6", "87.5", "__91.6__", "89.7", "84.2", "84.9", "92.4", "88.3"] },
          { name: "Skill4Harness (w/o Adapt.)", values: ["97.0", "**92.5**", "__96.0__", "85.9", "92.9", "87.7", "73.6", "96.3", "89.3"], highlight: true },
          { name: "Skill4Harness (w/ Adapt.)", values: ["—", "90.0", "94.2", "**93.8**", "96.6", "__90.9__", "__86.6__", "95.6", "**92.5**"], highlight: true }
        ],
        note: "Success rates (%) across standard LIBERO (Original) and the seven LIBERO-Plus perturbation dimensions."
      },
      {
        name: "RoboDojo Bimanual Manipulation Benchmark",
        headers: ["Method", "Generalization", "Memory", "Precision", "Long-Horizon", "Open", "Average"],
        rows: [
          { name: "VLAct", values: ["9.54 / 6.50", "0.66 / 0.56", "__20.62 / 15.25__", "20.12 / 13.67", "2.37 / 2.25", "10.66 / 7.60"] },
          { name: "InternVLA-A1.5", values: ["10.36 / 7.00", "4.93 / 3.56", "15.23 / 10.17", "23.80 / 13.75", "1.43 / 1.42", "11.15 / 7.14"] },
          { name: "π₀.₅", values: ["13.38 / 8.00", "5.78 / 4.56", "12.40 / 5.50", "23.54 / 14.67", "1.98 / 1.67", "11.41 / 6.91"] },
          { name: "Spatial Forcing", values: ["14.12 / 9.50", "5.43 / 4.11", "17.33 / 10.58", "23.26 / 14.58", "1.78 / 1.58", "12.38 / 8.04"] },
          { name: "Hy-Embodied-0.5-VLA", values: ["11.78 / 8.50", "13.37 / 12.11", "13.81 / 8.00", "25.74 / 14.92", "0.65 / 0.58", "13.07 / 8.80"] },
          { name: "EMERGE-Policy", values: ["__15.37 / 9.17__", "__25.00 / 22.51__", "12.40 / 7.38", "__29.54 / 17.42__", "__19.98 / 11.20__", "__20.46 / 13.54__"] },
          { name: "Skill4Harness", values: ["**27.71 / 25.00**", "**29.71 / 28.57**", "**40.13 / 37.50**", "**30.00 / 20.83**", "**34.17 / 33.33**", "**32.03 / 28.68**"], highlight: true }
        ],
        note: "Benchmark Score / Success Rate (%) across five bimanual capability dimensions on RoboDojo."
      },
      {
        name: "Skill-Level Execution Efficiency",
        headers: ["Method", "Tokens (M) ↓", "API Calls ↓", "API Time (min) ↓"],
        rows: [
          { name: "GPT-6 Astra", values: ["0.09", "12.4", "2.13"] },
          { name: "Skill4Harness", values: ["**0.07** (-22.2%)", "**4.6** (-62.9%)", "**0.57** (-73.2%)"], highlight: true }
        ],
        note: "Averaged over 20 matched RoboDojo subtasks. Delegating low-level control to VLA skill harnesses cuts API calls by 62.9% and waiting time by 73.2%."
      }
    ]
  },

  deployment: {
    text: "On a **Piper single-arm robot**, we evaluate **Skill4Harness** on an **8-stage long-horizon household task** (store strawberry in drawer → place plate on cabinet → place pear on plate) and a **4-stage sequential tube insertion task**. Under matched training and deployment budgets, **Skill4Harness** achieves **96%** end-to-end success on the 8-stage task (vs. **87%** for π₀.₅) and **82%** on tube insertion (vs. **76%** for π₀.₅), while maintaining **≥ 90%** success under lighting shifts, layout changes, and mid-execution interruptions.",
    figures: [
      {
        src: "assets/images/fig4-real-world.png",
        alt: "Real-world eight-stage long-horizon evaluation on Piper robot",
        caption: "**Real-World Eight-Stage Long-Horizon Evaluation.** Stage-wise instructions, invoked skills, and verification checks across 100 trials (**96%** vs. **87%** for π₀.₅)."
      }
    ],
    splitSection: {
      figure: {
        src: "assets/images/figs3-tube-insertion.png",
        alt: "Sequential tube insertion real-robot rollout",
        caption: "**Sequential Precision Tube Insertion.** Two consecutive pick-and-insert cycles reusing the same skill experts across 50 physical trials."
      },
      chart: {
        title: "Robustness & Skill Reuse",
        subtitle: "End-to-end real-robot success rates without human intervention (fixed checkpoint, no extra training).",
        groups: [
          {
            heading: "8-Stage Long-Horizon Perturbation Robustness",
            bars: [
              { label: "Unperturbed", meta: "100 trials", value: 96, tone: "primary" },
              { label: "Lighting Variation", meta: "50 trials", value: 94, tone: "teal" },
              { label: "Object-Layout Variation", meta: "50 trials", value: 90, tone: "teal" },
              { label: "Execution Interruption", meta: "50 trials", value: 90, tone: "teal" }
            ]
          },
          {
            heading: "4-Stage Sequential Tube Insertion (50 trials)",
            bars: [
              { label: "Skill4Harness", meta: "41 / 50", value: 82, badge: "+6%", tone: "primary" },
              { label: "π₀.₅ Baseline", meta: "38 / 50", value: 76, tone: "muted" }
            ]
          }
        ]
      }
    }
  },

  analysis: [
    {
      title: "Effect of Skill-Specific LoRA Specialization",
      text: "Replacing a single shared dense VLA with independent per-skill LoRA experts on the same frozen backbone boosts LIBERO-Plus robustness from **85.6% to 89.3% (+3.7 pp)** before any rollout adaptation.",
      table: {
        name: "Skill Specialization Ablation on LIBERO-Plus",
        headers: ["Configuration", "Robot State", "Language", "Layout", "Background", "Sensor", "Camera", "Light", "Overall"],
        rows: [
          { name: "Skill4Harness (Shared Dense)", values: ["**93.3**", "87.6", "81.9", "91.4", "81.9", "67.6", "95.2", "85.6"] },
          { name: "Skill4Harness (Skill LoRA)", values: ["92.5", "**96.0**", "**85.9**", "**92.9**", "**87.7**", "**73.6**", "**96.3**", "**89.3**"], highlight: true },
          { name: "Gain (Δ)", values: ["−0.8", "+8.4", "+4.0", "+1.5", "+5.8", "+6.0", "+1.1", "**+3.7**"] }
        ],
        note: "Comparison before rollout-based adaptation, isolating the benefit of per-skill LoRA experts."
      }
    },
    {
      title: "Multi-Round Rollout-Based Adaptation",
      text: "Running successive rollout-collection and LoRA-update cycles yields continuous gains on LIBERO-Plus, climbing from **89.3%** (unadapted) to **92.5%** in Round 1 and **93.5%** in Round 2 (**+4.2 pp** overall).",
      table: {
        name: "Successive Rollout Adaptation Rounds on LIBERO-Plus",
        headers: ["Adaptation Stage", "Robot State", "Language", "Layout", "Background", "Sensor", "Camera", "Light", "Overall"],
        rows: [
          { name: "Skill4Harness (w/o Adapt.)", values: ["92.5", "**96.0**", "85.9", "92.9", "87.7", "73.6", "96.3", "89.3"] },
          { name: "Skill4Harness (Round 1)", values: ["90.0", "94.2", "**93.8**", "**96.6**", "90.9", "**86.6**", "95.6", "92.5"] },
          { name: "Skill4Harness (Round 2)", values: ["**94.5**", "94.5", "93.5", "96.4", "**94.5**", "83.6", "**97.3**", "**93.5**"], highlight: true }
        ],
        note: "Success rates (%) across LIBERO-Plus perturbation dimensions over successive adaptation rounds."
      }
    }
  ],

  conclusion: "We presented **Emerge-Harness** (**Skill4Harness**), a Robot Use Agent framework aligning skill-level data construction, LoRA expert invocation, and rollout-driven policy adaptation. Across standard benchmarks, distribution shifts, bimanual tasks, and real-world long-horizon manipulation, Skill4Harness improves robustness, task success, and execution efficiency.",

  citation: {
    // 留空 "" 会自动隐藏网页底部的 BibTeX 模块和顶部 BibTeX 导航项；挂上 arXiv 后填回即可自动显示
    // bibtex: "@article{emergeharness2026,\n  title   = {Emerge-Harness: Harnessing Skill-Specialized VLA for Robot Use Agent System},\n  author  = {Peixuan Song and Qingchi Yu and Yezhen Wang and Ruping Chen and Samith Va and He Yin and Bin Qian and Fan Du and Xinrun Xu and Zhe Li and Zhirui Fang and Ziwei Wang and Weijian Deng and Xiu Li},\n  journal = {arXiv preprint arXiv:26XX.XXXXX},\n  year    = {2026}\n}"
    bibtex: ""
  },

  footer: "Emerge-Harness Project Page"
};
