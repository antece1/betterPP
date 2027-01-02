"""选给哪些好友送礼的弹窗：识别到的名单，带编号，打勾。"""

from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, CheckBox, MessageBoxBase, SingleDirectionScrollArea, SubtitleLabel


class FriendPicker(MessageBoxBase):
    def __init__(self, known: list[str], chosen: list[str], parent: QWidget, title: str, hint: str) -> None:
        super().__init__(parent)
        # 选过、但这次名单里没有的也列出来，免得一保存就丢了
        names = known + [n for n in chosen if n not in known]
        self.names = names
        self.checks: list[CheckBox] = []
        inner = QWidget()
        rows = QVBoxLayout(inner)
        for i, name in enumerate(names, 1):
            check = CheckBox(f"{i}. {name}")
            check.setChecked(name in chosen)
            rows.addWidget(check)
            self.checks.append(check)
        rows.addStretch(1)
        area = SingleDirectionScrollArea()
        area.setWidget(inner)
        area.setWidgetResizable(True)
        area.setMinimumSize(360, 360)
        area.enableTransparentBackground()
        self.viewLayout.addWidget(SubtitleLabel(title))
        self.viewLayout.addWidget(CaptionLabel(hint))
        self.viewLayout.addWidget(area)
        self.yesButton.setText("确定")
        self.cancelButton.setText("取消")

    def chosen(self) -> list[str]:
        return [n for n, c in zip(self.names, self.checks, strict=True) if c.isChecked()]


def pick_friends(
    known: list[str],
    chosen: list[str],
    parent: QWidget,
    title: str = "给谁送礼物",
    hint: str = "只送打勾的；一个都不勾 = 从名单最上面开始送",
) -> list[str] | None:
    """弹窗选好友；取消返回 None。"""
    dialog = FriendPicker(known, chosen, parent, title, hint)
    return dialog.chosen() if dialog.exec() else None
