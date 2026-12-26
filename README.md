## emoPulse scheduler  

 Loss-Bypass (ECC) closure-unneeded   
- ###### emo closure capture (ECC-System)  
- ###### emoPulse scheduler (v5.0.1 / adaptive)  

readme：[English](README.md) | [日本語](README_JA.md)  

Updates: v5.0.0 and later  
Rewrote the codebase; removed legacy settings and improved accuracy.  
Added standard LRScheduler compatibility and per-layer learning rates (per-param_group base LR and min/max bounds).  
Added self-referencing auto-tuning to loss-based convergence detection for more reliable auto-decay.  
Calculate automatic decay steps from a user-specified custom factor (reflecting user intent in automatic decay) ― v5.0.1  

---

emoPulse is a dynamic scheduler; it judges the training state from the loss value, because loss is the main driver of training.  
emoPulse (automatic LR control) isolates the control part of the EmoSens-family optimizer into a standalone module.  
Detailed explanation gets tedious, so to simplify: it's a damper—like a two-stage damper.  
Something like dNR for fine-tuning and c-est for scale adjustment—in short, it's a damping mechanism, a damper.  

Features:
Auto-decay into reverse cosine annealing when S/N ratio drops (convergence timing) (cooldw: 0.0 triggers auto-decay).  
Outlier-filtering damper stabilization for loss-based convergence detection, improving auto-decay reliability.  
Note: Cooldown supports standard cosine annealing during manual tuning; convergence detection helps prevent overfitting.  

<img width="1000" height="350" alt="emoPulse000" src="https://github.com/user-attachments/assets/e5063d0e-483c-400e-9a00-b1b8a7f7985e" />

---

The EmoSens-family optimizers have been succeeded by the QPOLA (QPOLARIS) optimizer.  
If you're interested, please give QPOLA a try (it also achieves statelessness as a side effect).  
QPOLA ： https://github.com/muooon/QPOLA  

---

#### Evolving architectures through Resonance Contraction  
Check out D-RNA, an evolved form of the Transformer, here.  
https://github.com/muooon/DRNA  

#### Want to customize the cosine scheduler even further?  
Check out the CosPar scheduler (fixed-type) here.  
https://github.com/muooon/CosPar-Scheduler  

#### Want to merge LoRAs or Models intuitively?  
Check out a fresh approach to merging with the CCSVD method here.  
https://github.com/muooon/CCSVD-method  

---  

##### “As long as there is loss, emoPulse(Heartbeat) will never stop —”  
###### An option that might allow reaching Flat Minima without Grokking  

---  

#### Learning Information, Everything is consolidated into the Loss value.  
###### The loss value is the model's shadow.  
###### The loss value embodies everything.  
###### The loss value tells you both the learning status and the model's condition.  
###### Feel the loss. Loss is the origin.  

---  

### About citations  

---

When citing this scheduler, please refer to the following sources:  

Official Code:  
https://github.com/muooon/EmoSens   

---

The emo series has learned much from Adam, Adafactor, Lion, and Tiger.  
Rather than being their successors, it is built upon a unique philosophy and design approach centered on "emotional mechanisms".  
It prioritizes generality, autonomy, and adaptability in pursuit of new paths for optimization, efficiency, and simplicity.  
In its development, we deeply appreciate the insights of those who came before us—and continue to explore new possibilities beyond them. 

---

### License Apache License 2.0 — see LICENSE for details.  

---

emo-based is an “emotion-driven” approach not found in existing. By building each sensor around an “emotion mechanism” that differentiates multi-EMA and scalarizes it via nonlinear transformation (tanh), we enhanced overall learning stability and ensured accuracy. This performs an autonomous cycle of “observation, judgment, decision, action, memory, and reflection,” akin to a biological central nervous system. (Please take a look at the paper.)  
