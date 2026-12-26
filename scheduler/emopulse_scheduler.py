import math
import statistics
import torch
from torch.optim.lr_scheduler import LRScheduler

"""
EmoPulseScheduler v5.0.1 (261225) (MAD Outlier Filter + Auto Inv-Cosine Decay)
An emotion-driven dynamic scheduler that feels loss and navigates learning rates.
S/N比の低下(収束タイミング)を検知し自動減衰(逆Cosine)へ移行する機能を付加 (cooldw：0.0で自動減衰)
lossによる収束検知に外れ値を除外するダンパー制振装置と自己参照自動調整を付加 (自動減衰の信頼性を向上させた)
標準 LRScheduler 互換化と層別学習率に対応 (各 param_group 基準LR･上下限保護)
自動減衰(逆Cosine)を完了するステップ数をユーザー指定値で設定する機能を付加 (auto_decay／無効：0.0)
Add automatic transition to inverse-cosine decay upon detecting a drop in SNR (auto decay when cooldw: 0.0)
Add an outlier-filtering damper mechanism to loss-based convergence detection (improving the reliability of automatic decay)
Added standard LRScheduler compatibility and support for per-layer learning rates (with base LR and min/max clamping per param_group).
Added support for a user-specified step count to complete automatic decay (inverse cosine) (auto_decay / disabled:0.0).
基本的に組み合わせる optimizer の期待するLR値を使ってください
Basically, please use the learning rate (LR) expected by the optimizer you are combining it with.
"""

# usage ／ 使い方
# --lr_scheduler_type=scheduler.emopulse_scheduler.EmoPulse
# --lr_scheduler_args "num_warmup_steps=30" "num_cooldw_steps=0.0" "auto_decay=0.5"
# Note：warmup / cooldw (0.0: Auto Inv-Cosine Decay, <= 1.0: Ratio Cos Decay, > 1.0: Step count Cos Decay).
# 備考：warmup / cooldw (0.0は自動逆Cos減衰、1.0以下は割合、1.0以上はstep数)


# ECC - emo closure capture (Loss-Bypass)
class _EmoLossBuffer:
    """1ステップ分の .backward() スカラー値を安全に収集･平均･リセットする管理クラス"""
    def __init__(self):
        self.samples: list[float] = []

    def record(self, tensor: torch.Tensor) -> None:
        # 0次元スカラー以外は対象外(誤認防止)
        if tensor.ndim != 0:
            return
        try:
            val = float(tensor.detach().item())
        except Exception:
            return
        # NaN / Inf は除外(誤認防止)
        if not math.isfinite(val):
            return
        self.samples.append(val)

    def consume_mean(self, default: float = 0.0) -> float:
        """現在のバッファの平均値を返しステップ境界としてバッファをリセットする"""
        if not self.samples:
            return default
        mean_val = sum(self.samples) / len(self.samples)
        self.samples.clear()
        return float(mean_val) if math.isfinite(mean_val) else default

    def reset(self) -> None:
        """ステップ境界での明示的リセット"""
        self.samples.clear()


_EMO_LOSS_BUFFER = _EmoLossBuffer()


def _install_emo_ecc() -> None:
    """二重パッチを防止しつつ torch.Tensor.backward にスカラー収集フックを適用する"""
    if getattr(torch.Tensor.backward, "_emo_ecc_patched", False):
        return

    _orig_backward = torch.Tensor.backward

    def _patched_backward(self, *args, **kwargs):
        _EMO_LOSS_BUFFER.record(self)
        return _orig_backward(self, *args, **kwargs)

    _patched_backward._emo_ecc_patched = True
    _patched_backward._emo_orig_backward = _orig_backward
    torch.Tensor.backward = _patched_backward
    print("🚩 emo-optim success ecc system ...")


class EmoPulse(LRScheduler):

    def __init__(self, optimizer,
                 num_warmup_steps=30,
                 num_cooldw_steps=0.0,
                 num_training_steps: int = 0,
                 auto_decay: float = 0.5,
                 last_epoch: int = -1):

        _install_emo_ecc()

        # 代表層(先頭グループ)から初期学習率を取得
        initial_lr = float(optimizer.param_groups[0].get('lr', 1.0)) if optimizer.param_groups else 1.0
        self._init_lr = initial_lr
        self.base_scale = initial_lr  # 代表層の基準LR(optimizer指定LR)
        self.group_base_scales = [float(group.get('lr', initial_lr)) for group in optimizer.param_groups]
        # 総step数 (自動取得)
        self.num_training_steps = num_training_steps
        # 収束検知stepに対する減衰長倍率(既定: 0.5) ※ トイモデルでは2.0程度が基準値
        self.auto_decay = (0.0 if auto_decay is None else float(auto_decay)) 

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

        # 基準値と最低値･絶対上限(全層の安全装置)
        self.emoScope, self.min_lim = 1.0, 1e-8
        self.hard_max_lim = 3e-3
        # 上限値スライド／小さい場合(例：1e-5以下など)でも上限を適切に設定(代表層)
        self.base_max_lim = max(min(initial_lr, self.hard_max_lim), self.min_lim)
        self.max_lim = self.base_max_lim
        self.decay_factor = 1.0
        self.stop_base = 0.0
        self.last_emo_pulse = float(max(min(initial_lr, self.base_max_lim), self.min_lim))
        # 履歴初期化
        self.dNR_hist, self.noise_est, self.d_est, self.c_est = 1.0, 1.0, 0.02, 0.0
        # 自動減衰の開始ステップ(None = 未開始)と減衰長・完了予定ステップ
        self.auto_decay_start = None
        self.auto_decay_len = None
        self.auto_decay_end = None

        # スケジューラ独自の状態保持用辞書
        self.state = {}
        self._computed_lrs = []

        super().__init__(optimizer, last_epoch)

        # 標準 LRScheduler の base_lrs と各グループの基準LRを同期
        self.group_base_scales = [float(lr) for lr in self.base_lrs]
        if self.group_base_scales:
            self.base_scale = self.group_base_scales[0]

        # 各グループの初期LRを保持･同期
        for idx, group in enumerate(self.optimizer.param_groups):
            base_lr = self.group_base_scales[idx]
            group['initial_lr'] = base_lr

        # 初回かつ｢ウォームアップ有効時｣のみ代表層は min_lim 他層も各層の上下限内でスライド
        if self.last_epoch <= 0 and self.num_warmup_steps > 0:
            ratio = self.min_lim / max(self.base_scale, 1e-12)
            computed = []
            for idx, group in enumerate(self.optimizer.param_groups):
                g_min, g_max = self._group_bounds(self.group_base_scales[idx])
                if idx == 0:
                    val = float(max(min(self.min_lim, g_max), g_min))
                else:
                    val = float(max(min(self.group_base_scales[idx] * ratio, g_max), g_min))
                group['lr'] = val
                computed.append(val)
            self._computed_lrs = computed
        else:
            self._computed_lrs = [float(group['lr']) for group in self.optimizer.param_groups]

        if self.last_epoch > 0:
            self.state['step'] = self.last_epoch

    def _calc_auto_decay_len(self, start_step: int) -> int:
      """検知ステップ(start_step)から減衰ステップ数を算出する。

      auto_decay が 0.0 以下(または None)の場合は倍率指定なしとして従来の残りステップ計算を使う。
      """
      has_remaining = self.num_training_steps > start_step
      scale = (
          float(self.auto_decay)
          if self.auto_decay is not None
          else 0.0
      )

      if scale <= 0.0:
        if has_remaining:
          return max(self.num_training_steps - start_step, 1)
        return max(start_step // 2, 1)

      decay_len = max(int(round(start_step * scale)), 1)
      if has_remaining:
        decay_len = max(min(decay_len, self.num_training_steps - start_step), 1)
      return decay_len

    def _group_bounds(self, base_lr: float) -> tuple[float, float]:
        """各層の基準LRを実質上限ベース(減衰連動)とし、絶対下限･絶対上限で保護する"""
        g_base_max = max(min(float(base_lr), self.hard_max_lim), self.min_lim)
        g_max = float(min(max(g_base_max * self.decay_factor, self.min_lim), self.hard_max_lim))
        g_min = float(self.min_lim)
        return g_min, g_max

    def _sync_group_scales_from_optimizer(self) -> None:
        """param_groups の構成が変わった場合でも各層の基準LRを維持･同期する"""
        current_groups = self.optimizer.param_groups
        if not current_groups:
            return
        if len(self.group_base_scales) != len(current_groups):
            synced = []
            for idx, group in enumerate(current_groups):
                if idx < len(self.group_base_scales):
                    synced.append(float(self.group_base_scales[idx]))
                else:
                    synced.append(float(group.get('initial_lr', group.get('lr', self.base_scale))))
            self.group_base_scales = synced

        self.base_lrs = [float(lr) for lr in self.group_base_scales]
        for idx, group in enumerate(current_groups):
            if 'initial_lr' not in group:
                group['initial_lr'] = self.group_base_scales[idx]
        self.base_scale = float(self.group_base_scales[0])
        self.base_max_lim = max(min(self.base_scale, self.hard_max_lim), self.min_lim)

    def state_dict(self):
        return {
            'emo_internal': {
                'base_scale': self.base_scale,
                'group_base_scales': list(self.group_base_scales),
                'dNR_hist': self.dNR_hist,
                'noise_est': self.noise_est,
                'd_est': self.d_est,
                'c_est': self.c_est,
                'num_warmup_steps': self.num_warmup_steps,
                'num_cooldw_steps': self.num_cooldw_steps,
                'num_training_steps': self.num_training_steps,
                'auto_decay': self.auto_decay,
                'auto_decay_start': self.auto_decay_start,
                'auto_decay_len': self.auto_decay_len,
                'auto_decay_end': self.auto_decay_end,
                'decay_factor': self.decay_factor,
                'stop_base': self.stop_base,
                'last_emo_pulse': self.last_emo_pulse,
            },
            'scheduler_state': self.state
        }

    def load_state_dict(self, state_dict):
        emo_internal = state_dict.get('emo_internal', None)
        if emo_internal:
            self.base_scale = emo_internal.get('base_scale', self._init_lr)
            saved_scales = emo_internal.get('group_base_scales')
            if isinstance(saved_scales, list) and len(saved_scales) == len(self.optimizer.param_groups):
                self.group_base_scales = [float(x) for x in saved_scales]
            else:
                self.group_base_scales = [
                    float(g.get('initial_lr', g.get('lr', self.base_scale)))
                    for g in self.optimizer.param_groups
                ]

            self.base_lrs = [float(lr) for lr in self.group_base_scales]
            for idx, group in enumerate(self.optimizer.param_groups):
                group['initial_lr'] = self.group_base_scales[idx]

            self.dNR_hist = emo_internal.get('dNR_hist', 1.0)
            self.noise_est = emo_internal.get('noise_est', 1.0)
            self.d_est = emo_internal.get('d_est', 0.02)
            self.c_est = emo_internal.get('c_est', 0.0)
            self.num_warmup_steps = emo_internal.get('num_warmup_steps', self.num_warmup_steps)
            self.num_cooldw_steps = emo_internal.get('num_cooldw_steps', self.num_cooldw_steps)
            raw_scale = emo_internal.get('auto_decay', self.auto_decay)
            self.auto_decay = 0.0 if raw_scale is None else float(raw_scale)
            self.auto_decay_start = emo_internal.get('auto_decay_start', self.auto_decay_start)

            # 再開時に総ステップ数が変更されていた場合は、新しい総ステップ数を優先して減衰長を再計算
            saved_total = emo_internal.get('num_training_steps', self.num_training_steps)
            if self.num_training_steps <= 0:
                self.num_training_steps = saved_total

            if self.auto_decay_start is not None:
              saved_len = emo_internal.get('auto_decay_len', None)
              saved_end = emo_internal.get('auto_decay_end', None)

              if saved_len is not None:
                self.auto_decay_len = max(int(saved_len), 1)
                self.auto_decay_end = (
                    int(saved_end)
                    if saved_end is not None
                    else self.auto_decay_start + self.auto_decay_len
                )
              elif saved_end is not None:
                self.auto_decay_end = max(
                    int(saved_end), self.auto_decay_start + 1
                )
                self.auto_decay_len = self.auto_decay_end - self.auto_decay_start
              else:
                self.auto_decay_len = self._calc_auto_decay_len(
                    self.auto_decay_start
                )
                self.auto_decay_end = self.auto_decay_start + self.auto_decay_len
            else:
              self.auto_decay_len = emo_internal.get(
                  'auto_decay_len', self.auto_decay_len
              )
              self.auto_decay_end = emo_internal.get('auto_decay_end', None)

            self.decay_factor = emo_internal.get('decay_factor', 1.0)
            self.stop_base = emo_internal.get('stop_base', self.stop_base)
            self.last_emo_pulse = float(emo_internal.get('last_emo_pulse', self.last_emo_pulse))

            # base_scale に合わせて代表層の上限キャップも再同期
            self.base_max_lim = max(min(self.base_scale, self.hard_max_lim), self.min_lim)
            self.max_lim = float(max(self.base_max_lim * self.decay_factor, self.min_lim))

        restored_state = state_dict.get('scheduler_state', {})
        if not isinstance(restored_state, dict):
            restored_state = {}
        self.state = restored_state

        # step が欠損している場合のフォールバック
        if 'step' not in self.state:
            if self.last_epoch > 0:
                self.state['step'] = self.last_epoch
            else:
                self.state['step'] = 0

        self.last_epoch = int(self.state['step'])
        self._step_count = self.last_epoch
        self._computed_lrs = [float(group['lr']) for group in self.optimizer.param_groups]

    def get_last_lr(self):
        '''ログ出力用'''
        return [float(group['lr']) for group in self.optimizer.param_groups]

    def get_lr(self):
        """LRScheduler 標準インターフェース互換の現在LR一覧を返す"""
        if self._computed_lrs and len(self._computed_lrs) == len(self.optimizer.param_groups):
            return list(self._computed_lrs)
        return [float(group['lr']) for group in self.optimizer.param_groups]

    def _filter_outlier_loss(self, raw_loss, window_size=20):
        '''MED / MAD とクリップ発生頻度の自己監視を組み合わせてクリップ幅を自動調整する'''
        raw_val = float(raw_loss)
        hist = self.state.setdefault('loss_hist', [])
        hist.append(raw_val)
        if len(hist) > window_size:
            del hist[0]

        # サンプルが少なすぎる間はそのまま通す
        if len(hist) < 5:
            return raw_val

        eps = 1e-8
        med = statistics.median(hist)
        mad = statistics.median(abs(x - med) for x in hist)

        # 現在の散らばり具合からベース倍率を算出(スケール非依存)
        rel_mad = mad / max(abs(med), eps)
        base_k = 1.5 + min(max(rel_mad * 5.0, 0.0), 2.0)

        # 過去のクリップ発生率(0.0〜1.0)と動的オフセットを state で保持
        clip_rate = self.state.get('mad_clip_rate', 0.0)
        k_adj = self.state.get('mad_k_adj', 0.0)

        # 現在の倍率でクリップされるかを仮判定
        effective_mad = max(mad, abs(med) * 1e-3, eps)
        k_min, k_max = 1.5, 4.0
        k_curr = min(max(base_k + k_adj, k_min), k_max)

        half_width = k_curr * effective_mad
        low = med - half_width
        high = med + half_width
        clipped_val = float(min(max(raw_val, low), high))
        is_clipped = 1.0 if clipped_val != raw_val else 0.0

        # クリップ発生率を滑らかに更新
        clip_rate = 0.9 * clip_rate + 0.1 * is_clipped
        self.state['mad_clip_rate'] = clip_rate

        # 目標クリップ率(例：10%前後)より多ければ広げ、ほぼなければ少し締める
        target_rate = 0.10
        if clip_rate > target_rate + 0.05:
            k_adj += 0.10
        elif clip_rate < target_rate * 0.5:
            k_adj -= 0.05

        # k_adj 自体も過度に暴れないよう [-0.5, +1.5] に制限
        k_adj = min(max(k_adj, -0.5), 1.5)
        self.state['mad_k_adj'] = k_adj

        # 確定した k_adj を反映して最終クリップ
        k_final = min(max(base_k + k_adj, k_min), k_max)
        final_half_width = k_final * effective_mad
        return float(min(max(raw_val, med - final_half_width), med + final_half_width))

    def _update_ema(self, loss_val):
        ema = self.state.setdefault('ema', {})
        ema['short'] = 0.3 * loss_val + 0.7 * ema.get('short', loss_val)
        ema['medium'] = 0.05 * loss_val + 0.95 * ema.get('medium', loss_val)
        ema['long'] = 0.01 * loss_val + 0.99 * ema.get('long', loss_val)
        return ema

    def _compute_scalar(self, ema):
        scale_base_l = max(ema['long'], 1e-6)
        scale_base_m = max(ema['medium'], 1e-6)

        # 中期と長期の相対的な乖離
        rel_ml = abs(ema['long'] - ema['medium']) / scale_base_l
        # 短期と中期の相対的な差(符号付き)
        diff_m = (ema['medium'] - ema['short']) / scale_base_m
        # 従来の長期基準の差(符号付き)
        diff_l = (ema['long'] - ema['short']) / scale_base_l

        # 前回との比較で｢乖離が縮まっているか｣を相対判定(初回は False 扱い)
        prev_rel_ml = self.state.get('prev_rel_ml', rel_ml)
        self.state['prev_rel_ml'] = rel_ml
        is_settling = rel_ml <= prev_rel_ml

        is_decaying = getattr(self, "auto_decay_start", None) is not None

        if (not is_decaying) and is_settling and abs(diff_m) > rel_ml and abs(diff_m) > self.noise_est:
            res_scalar = math.tanh(diff_m)
        else:
            res_scalar = math.tanh(diff_l)

        return res_scalar, scale_base_m

    def _apply_decay_limit(self, step_count, ema, noise):
        '''手動cos減衰および自動逆cos減衰の係数を算出し、代表層の self.max_lim に反映する'''
        decay_factor = 1.0

        if self.num_cooldw_steps > 0:
            if self.num_training_steps > 0:
                cooldw_start_step = max(0, self.num_training_steps - self.num_cooldw_steps)
                if step_count >= cooldw_start_step:
                    progress = (step_count - cooldw_start_step) / max(1, self.num_cooldw_steps)
                    progress = min(max(progress, 0.0), 1.0)
                    decay_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            # 自動減衰モード：逆Cos減衰(inv_cosine)で軟着陸させる
            self.stop_base = self.d_est - self.noise_est
            past_initial_drop = ema['long'] >= ema['medium']
            trend_buried = abs(self.c_est) <= noise

            if step_count >= self.num_warmup_steps:
                if self.auto_decay_start is None:
                    if past_initial_drop and self.stop_base > 0.0 and trend_buried:
                        self.auto_decay_start = step_count
                        self.auto_decay_len = self._calc_auto_decay_len(step_count)
                        self.auto_decay_end = self.auto_decay_start + self.auto_decay_len

                if self.auto_decay_start is not None:
                    decay_len = max(1, self.auto_decay_len or self._calc_auto_decay_len(self.auto_decay_start))
                    progress = (step_count - self.auto_decay_start) / decay_len
                    progress = min(max(progress, 0.0), 1.0)
                    # 逆Cos減衰：検知直後に安全圏へ落とし後半は低LRで馴染ませる
                    decay_factor = 1.0 - math.sin(0.5 * math.pi * progress)

        self.decay_factor = float(min(max(decay_factor, 0.0), 1.0))
        self.max_lim = float(max(self.base_max_lim * self.decay_factor, self.min_lim))

    def step(self, loss_val=None):
        '''
        毎ステップ、生のLossの数値を注入して学習率(emoPulse)を自動更新する
        引数なし (None) で呼ばれても ECC で Loss を自動回収する
        '''

        if loss_val is None:
            # 複数回 .backward() されても平均値を取得し、同時にステップ境界でリセット
            loss_val = _EMO_LOSS_BUFFER.consume_mean(default=0.0)
        else:
            # 明示的に loss_val が渡された場合も、前ステップの残留を消すためリセット
            _EMO_LOSS_BUFFER.reset()

        self._sync_group_scales_from_optimizer()

        # MAD外れ値クリップでタイムステップ抽選由来の突発ノイズを丸める
        filtered_loss = self._filter_outlier_loss(loss_val)

        # ステップ数のトラッキング(LRScheduler 標準カウンタも同期)
        step_count = self.state.get('step', 0) + 1
        self.state['step'] = step_count
        self._step_count = step_count
        self.last_epoch = step_count

        # loss-ema 正確化のウォームアップ(num_warmup_steps に統合)
        warmup_factor = min(step_count / max(self.num_warmup_steps, 1), 1.0)
        self.emoScope = warmup_factor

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

        # 手動cos減衰 / 自動逆cos減衰の計算と max_lim への適用を一元化
        self._apply_decay_limit(step_count, ema, noise)

        Noise_base = abs(scalar - trust) + 0.1
        d_base = abs(noise - d) + 0.1
        dNR_now_val = (d_base / Noise_base) ** 2

        if dNR_now_val >= self.dNR_hist and trust >= 0.5:
            self.dNR_hist = min(dNR_now_val, self.dNR_hist * 1.50)
        elif -0.5 <= trust <= 0.5:
            self.dNR_hist = dNR_now_val * 0.80

        # 基礎倍率 (10.0 ^ c_est) ベースのスケールになる
        emoChain = self.base_scale * max((10.0 ** self.c_est), 1e-3)

        # 代表層(グループ0)の実効値決定(max_lim / min_lim の安全装置を適用)
        emoPulse = float(max(min(self.dNR_hist * (emoChain * self.emoScope),
                                 self.max_lim), self.min_lim))
        self.last_emo_pulse = emoPulse
        # --- End emoPulse 機構 ---

        # 代表層の基準LRに対する変化倍率を算出：各層の基準LRへスライドしつつ層別上限･絶対上下限で保護
        slide_ratio = emoPulse / max(self.base_scale, 1e-12)

        computed = []
        for idx, group in enumerate(self.optimizer.param_groups):
            g_min, g_max = self._group_bounds(self.group_base_scales[idx])
            if idx == 0:
                lr_val = float(max(min(emoPulse, g_max), g_min))
            else:
                lr_val = float(max(min(self.group_base_scales[idx] * slide_ratio, g_max), g_min))
            group['lr'] = lr_val
            computed.append(lr_val)

        self._computed_lrs = computed
        return None