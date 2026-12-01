# Autonomous Cyber Defence with Deep Reinforcement Learning

A PPO based defensive agent for the **TTCP CAGE Challenge 2** (CybORG 2.1), built for my BSc Computer Science (Security and Forensics) dissertation at Cardiff University.

The agent plays the blue team on a simulated enterprise network, choosing high level defensive actions (monitor, analyse, deploy decoys, remove, restore) to stop an automated red team attacker while keeping the network available.

## Headline results

| | |
|---|---|
| Baseline agent | PPO + decoys, trained for 10M steps against the B-line red agent |
| Baseline mean reward | **-17.93** (30 episodes, seed 200) |
| Approaches compared | action masking, hierarchical control, recurrent policy, enterprise focus, reactive decoys, reward shaping, ensembles, extended 20M training |
| Key finding | [ONE SENTENCE: which approach helped or did not, and why] |
| Root cause analysis | [ONE SENTENCE: what drives the re-compromise cycles you found] |

Higher (closer to zero) is better. All numbers are from verified runs stored as CSV files in `CybORG/`.

## What this project does

1. **Wrapper architecture.** Custom Gym wrappers sit between CybORG and the PPO agent to simplify the action space, enrich observations, mask invalid actions and shape rewards. See `action_wrapper.py`, `decoy_wrapper.py`, `hierarchical_wrapper.py`, `obs_enhanced_wrapper.py` and `reward_shaping_wrapper.py`.
2. **Systematic evaluation.** Each optimisation approach is trained and evaluated under the same protocol (30 episodes, fixed seed 200) so results are directly comparable.
3. **Root cause analysis.** A closer look at why the defender gets re-compromised after removing the attacker, rather than only reporting scores.

## Figures

![Wrapper stack](images/figure1.png)
![Results](images/figure2.png)

[Replace with your best two figures, for example the wrapper stack diagram and the reward distribution plot.]

## Tech stack

Python 3.12, PyTorch 2.5.1, Stable Baselines3 2.7.1, sb3 contrib 2.7.1 (MaskablePPO), Gymnasium, CybORG 2.1.

## Run it

```bash
git clone https://github.com/aliramadhan-bh/ACD-DRL-dissertation
cd ACD-DRL-dissertation/CybORG
pip install -e .
pip install stable-baselines3==2.7.1 sb3-contrib==2.7.1 gymnasium==1.2.3 torch==2.5.1 numpy==2.4.3
```

Reproduce the baseline result:

```bash
python evaluate_ppo_blue.py --model models/ppo_decoys_bline_10m.zip --episodes 30 --seed 200
```

Other approaches have their own `evaluate_*.py` script and model file in `models/`. Full environment details are in `REPRODUCIBILITY.md`.

## Repo layout

| Path | What it is |
|---|---|
| `CybORG/` | CybORG environment plus my agents, wrappers, training and evaluation scripts |
| `CybORG/models/` | Trained PPO models |
| `CybORG/SEED200_*.csv` | Verified evaluation results per approach |
| `outputs/` | Generated outputs |
| `generate_figure_*.py` | Scripts that regenerate the dissertation figures |

## Credit

This builds on the CybORG platform and CAGE Challenge 2 scenario from the TTCP CAGE working group. The original challenge README is kept in `CybORG/` for reference. Their paper: Kiely, Bowman, Standen and Moir, *On Autonomous Agents in a Cyber Defence Environment* (arXiv:2309.07388, 2023).

## Licence

MIT. See `LICENSE`.

## Author

Ali Ramadhan, [LinkedIn](https://www.linkedin.com/in/ali-ahmed-ramadhan)
