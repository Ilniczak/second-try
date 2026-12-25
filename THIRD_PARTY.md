# What this builds on

| What | From | Licence |
|---|---|---|
| Trained policies `act_aloha_sim_transfer_cube_human` and `act_aloha_sim_insertion_human` | [lerobot](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) on Hugging Face | Apache-2.0 |
| Simulated robot and tasks | [gym-aloha](https://github.com/huggingface/gym-aloha) | Apache-2.0 |
| ACT, the method behind the policies | [Zhao et al. 2023](https://arxiv.org/abs/2304.13705) | |
| Recordings of real robots | public LeRobot datasets, named in `results/real_datasets.csv` | each dataset has its own |

The weights and the recordings are downloaded when you run the code. None of them is stored in this repository.
