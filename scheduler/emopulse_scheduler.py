import math
import statistics
import torch
from torch.optim.lr_scheduler import _LRScheduler

"""
EmoPulseScheduler v3.9.6+ (261220) (MAD Outlier Filter + Auto Inv-Cosine Decay)
An emotion-driven dynamic scheduler that feels loss and navigates learning rates.
S/N比の低下(収束タイミング)を検知し自動減衰(逆Cosine)へ移行する機能を付加 (cooldw：0.0で自動減衰)
lossによる収束検知にも外れ値を除外するダンパー制振装置を付加 (自動減衰の信頼性を向上させた)
Add automatic transition to inverse-cosine decay upon detecting a drop in SNR (auto decay when cooldw: 0.0)
Add an outlier-filtering damper mechanism to loss-based convergence detection (improving the reliability of automatic decay)
Recommended Learning Rate(rLR) ／ 学習率推奨値 は以下です
TF(Transformer), Unet(SD, SDXL, etc), FFT(Full-Fine-Tuneing)
rLR |Type:LoRA/FFT| TF:1e-5, Unet:1e-4, etc...
基本的に組み合わせる optimizer の期待するLR値を使ってください
Basically, please use the learning rate (LR) expected by the optimizer you are combining it with.
"""

# usage ／ 使い方
# --lr_scheduler_type=scheduler.emopulse_scheduler.EmoPulse
# --lr_scheduler_args "num_warmup_steps=50" "num_cooldw_steps=0.0" "boost=1.0"
# Note：warmup / cooldw (0.0: Auto Inv-Cosine Decay, <= 1.0: Ratio Cos Decay, > 1.0: Step count Cos Decay).
# 備考：warmup / cooldw (0.0は自動逆Cos減衰、1.0以下は割合、1.0以上はstep数)


# ECC - emo closure capture (Loss-Bypass)
if not hasattr(torch.optim.Optimizer, "_manual_loss"):
    torch.optim.Optimizer._manual_loss = 0.0

    # backward-cap (一度だけ実行されるようにする)
    _old_backward = torch.Tensor.backward
    def _new_backward(self, *args, **kwargs):
        if self.ndim == 0:
            try:
                torch.optim.Optimizer._manual_loss = self.item()
            except:
                pass
        return _old_backward(self, *args, **kwargs)
    torch.Tensor.backward = _new_backward
    print("🚩 emo-optim success ecc system ...")


class EmoPulse(_LRScheduler):

    def __init__(self, optimizer,
                 boost: float = 1.0,
                 num_warmup_steps = 30,
                 num_cooldw_steps = 0.0,
                 num_training_steps: int = 0,
                 last_epoch: int = -1):

        # オプティマイザの param_groups から初期学習率を自動取得する
        initial_lr = optimizer.param_groups[0].get('lr', 1.0)
        self._init_lr = initial_lr
        self.base_scale = initial_lr # optimizer指定LR
        self.boost = boost           # 拡張倍率(LoRA等は10.0倍化可)
        self.num_training_steps = num_training_steps # 総step数 (自動取得)

        # ウォームアップステップ数 (0.0は無効、1.0以下は割合、1.0超はステップ数)
        if 0.0 < num_warmup_steps <= 1.0 and num_training_steps > 0:
            self.num_warmup_steps = int(num_warmup_steps * num_training_steps)
        else:
            self.num_warmup_steps = int(num_warmup_steps)

        # クールダウンステップ数 (0.0は自動逆Cos減衰、1.0以下は割合、1.0超はステップ数)
        if 0.0 < num_cooldw_steps <= 1.0 and num_training_steps > 0:
            self.num_cooldw_steps = int(num_cooldw_steps * num_training_steps)
        else:
            self.num_cooldw_steps = int(num_cooldw_steps)

        # 基準値と最低値
        self.emoScope, self.min_lim = 1.0, 1e-8
        # 上限値スライド／小さい場合(例：1e-5以下など)でも上限を適切に設定
        lim_boost = boost  # 拡張倍率(LoRA等は10.0倍化可) 固定３倍化ではなく任意値へ
        self.base_max_lim = max(min(initial_lr * lim_boost, 3e-3), 3e-8)
        self.max_lim = self.base_max_lim
        # 履歴初期化
        self.dNR_hist, self.noise_est, self.d_est, self.c_est = 1.0, 1.0, 0.02, 0.0
        # 自動減衰の開始ステップ(None = 未開始)
        self.auto_decay_start = None
        self.auto_decay_len = None

        # スケジューラ独自の状態保持用辞書
        self.state = {}

        super().__init__(optimizer, last_epoch)

        # 初回かつ｢ウォームアップ有効時｣のみ学習率ゼロ(最小値)にする
        if self.last_epoch <= 0 and self.num_warmup_steps > 0:
            for group in self.optimizer.param_groups:
                group['lr'] = self.min_lim

        if self.last_epoch > 0:
            self.state['step'] = self.last_epoch

    def state_dict(self):
        return {
            'emo_internal': {
                'base_scale': self.base_scale,
                'dNR_hist': self.dNR_hist,
                'noise_est': self.noise_est,
                'd_est': self.d_est,
                'c_est': self.c_est,
                'boost': self.boost,
                'num_warmup_steps': self.num_warmup_steps,
                'num_cooldw_steps': self.num_cooldw_steps,
                'num_training_steps': self.num_training_steps,
                'auto_decay_start': self.auto_decay_start,
                'auto_decay_len': self.auto_decay_len,
            },
            'scheduler_state': self.state
        }

    def load_state_dict(self, state_dict):
        emo_internal = state_dict.get('emo_internal', None)
        if emo_internal:
            self.base_scale = emo_internal.get('base_scale', self._init_lr)
            self.dNR_hist = emo_internal.get('dNR_hist', 1.0)
            self.noise_est = emo_internal.get('noise_est', 1.0)
            self.d_est = emo_internal.get('d_est', 0.02)
            self.c_est = emo_internal.get('c_est', 0.0)
            self.boost = emo_internal.get('boost', self.boost)
            self.num_warmup_steps = emo_internal.get('num_warmup_steps', self.num_warmup_steps)
            self.num_cooldw_steps = emo_internal.get('num_cooldw_steps', self.num_cooldw_steps)
            self.auto_decay_start = emo_internal.get('auto_decay_start', self.auto_decay_start)

            # 再開時に総ステップ数が変更されていた場合は、新しい総ステップ数を優先して減衰長を再計算
            saved_total = emo_internal.get('num_training_steps', self.num_training_steps)
            if self.num_training_steps <= 0:
                self.num_training_steps = saved_total

            if self.auto_decay_start is not None:
                if self.num_training_steps > self.auto_decay_start:
                    self.auto_decay_len = max(self.num_training_steps - self.auto_decay_start, 1)
                else:
                    self.auto_decay_len = emo_internal.get('auto_decay_len', self.auto_decay_len)
            else:
                self.auto_decay_len = emo_internal.get('auto_decay_len', self.auto_decay_len)

            # base_scale / boost に合わせて上限キャップも再同期
            self.base_max_lim = max(min(self.base_scale * self.boost, 3e-3), 3e-8)
            self.max_lim = self.base_max_lim

        self.state = state_dict.get('scheduler_state', {})

    def get_last_lr(self):
        '''ログ出力用'''
        return [group['lr'] for group in self.optimizer.param_groups]

    def _filter_outlier_loss(self, raw_loss, window_size=20):
        '''直近20stepのMAD(中央値絶対偏差)を用いてタイムステップ抽選の極端な外れ値をクリップする'''
        hist = self.state.setdefault('loss_hist', [])
        hist.append(float(raw_loss))
        if len(hist) > window_size:
            del hist[0]

        if len(hist) < 5:
            return float(raw_loss)

        med = statistics.median(hist)
        mad = statistics.median(abs(x - med) for x in hist) + 1e-8
        low = med - 1.5 * mad
        high = med + 1.5 * mad
        return float(min(max(raw_loss, low), high))

    def _update_ema(self, loss_val):
        ema = self.state.setdefault('ema', {})
        ema['short'] = 0.3 * loss_val + 0.7 * ema.get('short', loss_val)
        ema['medium'] = 0.05 * loss_val + 0.95 * ema.get('medium', loss_val)
        ema['long'] = 0.01 * loss_val + 0.99 * ema.get('long', loss_val)
        return ema

    def _compute_scalar(self, ema):
        scale_base_l = max(ema['long'], 1e-5)
        scale_base_m = max(ema['medium'], 1e-5)
        diff_base = ema['long'] - ema['short']
        diff_l = diff_base / scale_base_l
        diff_m = diff_base / scale_base_m

        if abs(diff_l) < 0.05:
            res_scalar = math.tanh(diff_l)
        elif abs(diff_m) * scale_base_m < abs(diff_l) * scale_base_l:
            res_scalar = math.tanh(diff_m)
        else:
            res_scalar = math.tanh(diff_l)

        return res_scalar, scale_base_m

    def step(self, loss_val=None):
        '''
        毎ステップ、生のLossの数値を注入して学習率(emoPulse)を自動更新する
        引数なし (None) で呼ばれても ECC で Loss を自動回収する
        '''

        if loss_val is None:
            loss_val = getattr(torch.optim.Optimizer, '_manual_loss', 0.0)

        # MAD外れ値クリップでタイムステップ抽選由来の突発ノイズを丸める
        filtered_loss = self._filter_outlier_loss(loss_val)

        # ステップ数のトラッキング
        step_count = self.state.get('step', 0) + 1
        self.state['step'] = step_count

        # loss-ema 正確化のウォームアップ（num_warmup_steps に統合）
        warmup_factor = min(step_count / max(self.num_warmup_steps, 1), 1.0)
        self.emoScope = warmup_factor

        # 手動クールダウン指定時は従来の通常cos減衰を維持
        self.max_lim = self.base_max_lim
        if self.num_cooldw_steps > 0 and self.num_training_steps > 0:
            cooldw_start_step = max(0, self.num_training_steps - self.num_cooldw_steps)
            if step_count >= cooldw_start_step:
                progress = (step_count - cooldw_start_step) / max(1, self.num_cooldw_steps)
                progress = min(max(progress, 0.0), 1.0)
                cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
                self.max_lim = float(max(self.base_max_lim * cosine_factor, self.min_lim))

        # EMA更新･スカラー生成(外れ値フィルタ済みのLossを使う)
        ema = self._update_ema(filtered_loss)
        scalar, scale_base_m = self._compute_scalar(ema)
        trust = math.copysign((1.0 - abs(scalar)), scalar)

        # --- Start emoPulse 機構 ---
        self.noise_est = 0.97 * self.noise_est + 0.03 * abs(scalar)
        self.d_est = 0.97 * self.d_est + 0.03 * abs(trust)
        self.c_est = 0.7 * self.c_est + 0.3 * scalar
        noise = max(self.noise_est, 1e-10)
        d = self.d_est

        Noise_base = abs(scalar - trust) + 0.1
        d_base = abs(noise - d) + 0.1
        dNR_now_val = (d_base / Noise_base) ** 2

        if dNR_now_val >= self.dNR_hist and trust >= 0.5:
            self.dNR_hist = min(dNR_now_val, self.dNR_hist * 1.50)
        elif -0.5 <= trust <= 0.5:
            self.dNR_hist = dNR_now_val * 0.80

        # 基礎倍率 (100.0 ^ c_est) ベースのスケールになる
        cest_boost = self.boost * 10.0 # 拡張倍率(LoRA等は10.0倍化可)
        emoChain = self.base_scale * max((cest_boost ** self.c_est), 1e-3)

        # 最終学習率の実効値決定
        emoPulse = float(max(min(self.dNR_hist * (emoChain * self.emoScope),
                                 self.max_lim), self.min_lim))

        # --- End emoPulse 機構 ---

        # 自動減衰モード時は逆Cos減衰(inv_cosine)で軟着陸させる
        self.stop_base = self.d_est - self.noise_est
        past_initial_drop = ema['long'] >= ema['medium']
        trend_buried = abs(self.c_est) <= noise

        if self.num_cooldw_steps <= 0 and step_count >= self.num_warmup_steps:
            if self.auto_decay_start is None:
                if past_initial_drop and self.stop_base > 0.0 and trend_buried:
                    self.auto_decay_start = step_count
                    if self.num_training_steps > step_count:
                        self.auto_decay_len = max(self.num_training_steps - step_count, 1)
                    else:
                        self.auto_decay_len = max(step_count // 2, 1)

            if self.auto_decay_start is not None:
                progress = (step_count - self.auto_decay_start) / max(1, self.auto_decay_len or 1)
                progress = min(max(progress, 0.0), 1.0)
                # 逆Cos減衰：検知直後に安全圏へ落とし後半は低LRで馴染ませる
                inv_cosine_factor = 1.0 - math.sin(0.5 * math.pi * progress)
                emoPulse = float(max(min(emoPulse * inv_cosine_factor, self.max_lim), self.min_lim))

        # 紐付けられたオプティマイザの学習率をすべて上書き更新
        for group in self.optimizer.param_groups:
            group['lr'] = emoPulse

        return emoPulse
