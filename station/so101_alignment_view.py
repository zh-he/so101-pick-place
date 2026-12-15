"""Compact live alignment table for the SO-101 workstation."""
import time
import tkinter as tk
from studio_i18n import Label

from so101_episode_control import ALIGNMENT_HOLD_SECONDS, JOINTS, START_TOLERANCES


JOINT_NAMES = {
    "shoulder_pan.pos": "底座旋转",
    "shoulder_lift.pos": "肩部抬升",
    "elbow_flex.pos": "肘部屈伸",
    "wrist_flex.pos": "腕部俯仰",
    "wrist_roll.pos": "腕部旋转",
    "gripper.pos": "夹爪",
}

from studio_theme import WHITE as PAPER, INK, MUTED, LINE as RULE
WARNING = "#894D0D"
FONT = ("Microsoft YaHei UI", 9)
EMPHASIS = ("Microsoft YaHei UI", 9, "bold")


class AlignmentPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER, padx=10, pady=4)
        self._last_reading = None
        self._waiting_phase = None
        self.cells = {}
        self.columnconfigure(0, minsize=76)
        for row in (0, 1, 3, 4, 5, 7):
            self.rowconfigure(row, pad=3)
        title = self._label("主从臂对齐", font=EMPHASIS, anchor="w")
        title.grid(row=0, column=0, sticky="w", pady=(0, 3))
        self.hint = self._label("", color=INK, anchor="w")
        self.hint.grid(row=0, column=1, columnspan=len(JOINTS), sticky="ew", pady=(0, 3))
        for row, text in ((1, "关节"), (3, "主臂当前"), (4, "从臂目标"), (5, "目标减当前"), (7, "允许相差")):
            self._label(text, color=MUTED, anchor="w").grid(row=row, column=0, sticky="w")
        for column, joint in enumerate(JOINTS, 1):
            self.columnconfigure(column, weight=1, uniform="joint")
            self._label(JOINT_NAMES[joint], font=EMPHASIS).grid(row=1, column=column)
            group = []
            for row in (3, 4, 5):
                value = self._label("—")
                value.grid(row=row, column=column, sticky="ew")
                group.append(value)
            self.cells[joint] = group
            unit = " 个百分点" if joint == "gripper.pos" else "°"
            self._label(f"±{START_TOLERANCES[joint]:g}{unit}", color=MUTED).grid(row=7, column=column)
        for row in (2, 6):
            tk.Frame(self, bg=RULE, height=1).grid(
                row=row, column=0, columnspan=1 + len(JOINTS), pady=1, sticky="ew"
            )

    def _label(self, text, *, color=INK, font=FONT, anchor="center"):
        return Label(self, text=text, bg=PAPER, fg=color, font=font,
                        anchor=anchor, bd=0, padx=0, pady=0)

    def show_reading(self, reading, phase):
        if phase in ("idle", "connecting") or reading is None or time.monotonic() - reading.sampled_at > 1.5:
            if self._waiting_phase != phase:
                self.hint.configure(text="开始采集后显示实时读数。" if phase == "idle" else "正在等候关节读数…",
                                    fg=MUTED)
                for group in self.cells.values():
                    for cell in group:
                        cell.configure(text="—", fg=MUTED, font=FONT)
            self._waiting_phase, self._last_reading = phase, None
            return
        if self._last_reading is reading:
            return
        self._last_reading, self._waiting_phase = reading, None
        aligned = 0
        for joint, (leader_cell, follower_cell, delta_cell) in self.cells.items():
            leader, follower = reading.leader[joint], reading.follower[joint]
            delta = follower - leader
            within = abs(delta) <= START_TOLERANCES[joint]
            aligned += within
            gripper = joint == "gripper.pos"
            unit = "%" if gripper else "°"
            leader_cell.configure(text=f"{leader:.1f}{unit}", fg=INK)
            follower_cell.configure(text=f"{follower:.1f}{unit}", fg=INK)
            delta_cell.configure(text=f"{delta:+.1f}{' 点' if gripper else '°'}",
                                 fg=MUTED if within else WARNING, font=FONT if within else EMPHASIS)
        if reading.final_reset:
            message = "最后一条已保存，正在手动复位。"
        elif reading.within_limits:
            held = min(reading.held_s, ALIGNMENT_HOLD_SECONDS)
            message = f"{len(JOINTS)}/{len(JOINTS)} 已对齐　保持 {held:.1f} / {ALIGNMENT_HOLD_SECONDS:g} 秒"
        else:
            joint = reading.worst
            leader, follower = reading.leader[joint], reading.follower[joint]
            if joint == "gripper.pos":
                direction = "张开" if follower > leader else "收拢"
                instruction = f"先{direction}主臂夹爪　{leader:.1f}% → {follower:.1f}%"
            else:
                direction = "增大" if follower > leader else "减小"
                instruction = f"先{direction}主臂{JOINT_NAMES[joint]}读数　{leader:.1f}° → {follower:.1f}°"
            message = f"{aligned}/{len(JOINTS)} 已对齐　{instruction}"
        self.hint.configure(text=message, fg=INK)
