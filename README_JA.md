## emoPulse scheduler  

 Loss-Bypass (ECC) closure-unneeded   
- ###### emo closure capture (ECC-System)  
- ###### emoPulse scheduler (v5.0.1 / adaptive)  

readme：[English](README.md) | [日本語](README_JA.md)  

更新内容：v5.0.0以降  
全コード刷新／形骸化した設定などを削除し精度向上などの修正をした  
標準 LRScheduler 互換化と層別学習率に対応 (各 param_group 基準LR･上下限保護)  
Lossによる収束検知に自己参照自動調整機能を付加 (自動減衰の信頼性向上)  
自動減衰step数をユーザー指定による任意の係数から算出 (自動減衰にユーザー意思を反映) ― v5.0.1  

---

emoPulse は、動的スケジューラです、Loss値 から学習状態を判断します、学習の主役はLossです、  
emoPulse(自動LR制御)は、EmoSens系optimizerの制御部分を単独化したものです、  
これの説明を細かくいうと面倒なので単純化するとダンパーです、２段階ダンパーみたいなものです、  
dNR：精密調整、c-est：スケール調整、みたいな、ようするに制振機構で、ダンパーです、  

特徴：  
S/N比の低下(収束タイミング)を検知し自動減衰(逆Cosine)へ移行する機能 (cooldw：0.0で自動減衰)  
Lossによる収束検知にも外れ値を除外するダンパー制振機能 (自動減衰の信頼性を向上させました)  
※ クールダウン機能は手動調整時は普通Cosineを行える、収束検知は過学習抑制に効果的です  

<img width="1000" height="350" alt="emoPulse000" src="https://github.com/user-attachments/assets/e5063d0e-483c-400e-9a00-b1b8a7f7985e" />

---

EmoSens系optimizer は、QPOLA(QPOLARIS) optimizer へ引き継がれました、  
ご興味ありましたら QPOLA をぜひお使いください (副次的効果としてステートレスを達成しています)  
QPOLA ： https://github.com/muooon/QPOLA  

---

#### 共鳴収縮法によるアーキテクチャの進化  
こちらにて Transformer の進化型 D-RNA を紹介しています  
https://github.com/muooon/DRNA  

#### cos スケジューラをもっとカスタマイズしたい  
こちらにて CosPar スケジューラ(固定型)を紹介しています  
https://github.com/muooon/CosPar-Scheduler  

#### LoRA / Model を直感的にマージしたい  
こちらにて CCSVD メソッド による新感覚統合を紹介しています  
https://github.com/muooon/CCSVD-method  

---

#### Loss あるかぎり emoPulse(鼓動) はやまない ――  
##### Grokking を経ずに フラットミニマ へ到達できるかもしれない選択肢 

---  

### 学習の情報、そのすべては Loss値 に集約されている  
##### Loss値はモデルのshadowである、  
##### Loss値にすべてが集約されている、  
##### 学習状況もモデル状況もLoss値が教えてくれる、  
##### Lossを感じろ、 Lossこそオリジン(原点)だ、  

---  

### 引用について / About citations  

---

このスケジューラについて引用をなさる場合は、以下をご紹介ください  

Official Code:  
https://github.com/muooon/EmoSens  

---

emoシリーズは、Adam、Adafactor、Lion、Tiger、等から多くを学びました  
これらの後継ではなく独自の思想や設計による"感情機構"というアプローチにより構築されています  
汎用性・自律性・適応性を重視し新たな最適化や効率化や簡易化を追求しています  
この開発において先人たちの知見に深く感謝しつつ今後も新しい可能性を探究します  

---

### ライセンス Apache License 2.0 — 詳細は LICENSE をご覧ください  

---

emo系は既存にはない｢感情駆動型｣です。multi-emaを差分化し非線形変換(tanh)でscalar化した｢感情機構｣を中心に、各センサーを構築することで学習全体の安定性を向上させ正確性を確保しました、これらは生物の中枢神経系のように｢観察、判断、決定、行動、記憶、反省｣という自律サイクルを行います(論文をぜひご覧ください)  
