"""Multi-screen touchscreen UI for Purin MaixCAM Pro (Home, Pairing, Connectors, Collection)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from purin_maixcam.vision_tracker import AmbientAudioKind, PersonPose

ScreenId = Literal["home", "pairing", "pairing_qr", "connectors", "collection"]
UiAction = Literal[
    "none",
    "exit_app",
    "go_home",
    "open_pairing",
    "open_pairing_qr",
    "unpair_arm",
    "unpair_confirm",
    "open_connectors",
    "toggle_snapshot",
    "toggle_listen",
    "open_collection",
    "toggle_vision",
    "toggle_audio",
    "toggle_pause",
    "screen_off",
]

FONT_CANDIDATES: tuple[str, ...] = (
    "/maixapp/share/font/SourceHanSansCN-Regular.otf",
    "/maixapp/share/font/sans.ttf",
)


@dataclass(frozen=True, slots=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h


@dataclass(slots=True)
class HudMetrics:
    pausing: bool = False
    paused: bool = False
    live_capture: str = ""
    sensor_error: str | None = None
    person_present: bool = False
    ambient_audio: AmbientAudioKind = "quiet"
    music_suppressed: bool = False
    recording_speech: bool = False
    pending_uploads: int = 0
    sent_spans: int = 0
    sent_audio: int = 0
    last_error: str | None = None


@dataclass(slots=True)
class AppUiState:
    screen: ScreenId = "home"
    paired: bool = False
    device_name: str = "MaixCAM Pro"
    server_url: str = ""
    device_id: str = ""
    allow_snapshot: bool = False
    allow_listen: bool = False
    collect_vision: bool = True
    collect_audio: bool = True
    audio_hw_enabled: bool = True
    unpair_confirm_until: float = 0.0
    feedback: str = ""
    feedback_error: bool = False
    qr_hint: str = "请将 Purin 管理后台「添加设备」二维码对准取景框"
    connector_active: bool = False
    connector_status: str = ""
    metrics: HudMetrics = field(default_factory=HudMetrics)
    poses: tuple[PersonPose, ...] = ()


@dataclass(frozen=True, slots=True)
class HomeLayout:
    nav_btn: Rect
    pairing_card: Rect
    connectors_card: Rect
    collection_card: Rect


@dataclass(frozen=True, slots=True)
class PairingLayout:
    nav_btn: Rect
    info_card: Rect
    scan_btn: Rect
    unpair_btn: Rect | None


@dataclass(frozen=True, slots=True)
class ConnectorsLayout:
    nav_btn: Rect
    snapshot_card: Rect
    listen_card: Rect
    status_card: Rect
    bottom_btn: Rect


@dataclass(frozen=True, slots=True)
class CollectionLayout:
    nav_btn: Rect
    vision_btn: Rect
    audio_btn: Rect
    pause_btn: Rect
    screen_off_btn: Rect
    pair_btn: Rect


def _header_height(height: int) -> int:
    return max(52, round(height * 0.133))


def build_home_layout(width: int, height: int) -> HomeLayout:
    hdr_h = _header_height(height)
    margin = max(14, round(width * 0.031))
    gap = max(12, round(width * 0.025))
    card_w = (width - margin * 2 - gap * 2) // 3
    card_y = hdr_h + max(16, round(height * 0.05))
    footer_h = max(48, round(height * 0.12))
    card_h = max(160, height - card_y - footer_h - 8)
    nav_btn = Rect(12, (hdr_h - 44) // 2, 108, 44)
    c1 = Rect(margin, card_y, card_w, card_h)
    c2 = Rect(margin + card_w + gap, card_y, card_w, card_h)
    c3_x = margin + (card_w + gap) * 2
    c3 = Rect(c3_x, card_y, width - margin - c3_x, card_h)
    return HomeLayout(
        nav_btn=nav_btn,
        pairing_card=c1,
        connectors_card=c2,
        collection_card=c3,
    )


def build_pairing_layout(width: int, height: int, *, paired: bool) -> PairingLayout:
    hdr_h = _header_height(height)
    pad = max(18, round(width * 0.038))
    nav_btn = Rect(12, (hdr_h - 44) // 2, 108, 44)
    btn_h = max(54, round(height * 0.135))
    btn_y = height - btn_h - max(14, round(height * 0.035))
    info_y = hdr_h + max(12, round(height * 0.03))
    info_h = max(140, btn_y - info_y - max(46, round(height * 0.10)))
    info_card = Rect(pad, info_y, width - pad * 2, info_h)
    if paired:
        gap = 16
        half_w = (width - pad * 2 - gap) // 2
        scan_btn = Rect(pad, btn_y, half_w, btn_h)
        right_w = width - pad * 2 - half_w - gap
        unpair_btn: Rect | None = Rect(pad + half_w + gap, btn_y, right_w, btn_h)
    else:
        scan_btn = Rect(pad, btn_y, width - pad * 2, btn_h)
        unpair_btn = None
    return PairingLayout(
        nav_btn=nav_btn,
        info_card=info_card,
        scan_btn=scan_btn,
        unpair_btn=unpair_btn,
    )


def build_connectors_layout(width: int, height: int) -> ConnectorsLayout:
    hdr_h = _header_height(height)
    pad = max(18, round(width * 0.038))
    nav_btn = Rect(12, (hdr_h - 44) // 2, 108, 44)
    card_h = max(78, round(height * 0.205))
    gap = max(10, round(height * 0.026))
    y1 = hdr_h + gap + 4
    y2 = y1 + card_h + gap
    btn_h = max(52, round(height * 0.128))
    btn_y = height - btn_h - max(12, round(height * 0.03))
    status_y = y2 + card_h + gap
    status_h = max(44, btn_y - status_y - gap)
    full_w = width - pad * 2
    return ConnectorsLayout(
        nav_btn=nav_btn,
        snapshot_card=Rect(pad, y1, full_w, card_h),
        listen_card=Rect(pad, y2, full_w, card_h),
        status_card=Rect(pad, status_y, full_w, status_h),
        bottom_btn=Rect(pad, btn_y, full_w, btn_h),
    )


def build_collection_layout(width: int, height: int) -> CollectionLayout:
    hdr_h = _header_height(height)
    nav_btn = Rect(10, (hdr_h - 44) // 2, 104, 44)
    pad = 12
    gap = 12
    row_h = max(48, round(height * 0.118))
    y2 = height - row_h - 8
    y1 = y2 - row_h - 8
    half_w = (width - pad * 2 - gap) // 2
    right_w = width - pad * 2 - half_w - gap
    pair_pad = max(20, round(width * 0.04))
    pair_h = max(56, round(height * 0.135))
    pair_btn = Rect(pair_pad, height - pair_h - 18, width - pair_pad * 2, pair_h)
    return CollectionLayout(
        nav_btn=nav_btn,
        vision_btn=Rect(pad, y1, half_w, row_h),
        audio_btn=Rect(pad + half_w + gap, y1, right_w, row_h),
        pause_btn=Rect(pad, y2, half_w, row_h),
        screen_off_btn=Rect(pad + half_w + gap, y2, right_w, row_h),
        pair_btn=pair_btn,
    )


def resolve_tap(
    state: AppUiState,
    width: int,
    height: int,
    x: int,
    y: int,
    *,
    now_mono: float,
) -> UiAction:
    """Map a single touchscreen tap to a semantic UI action."""
    if state.screen == "home":
        home = build_home_layout(width, height)
        if home.nav_btn.contains(x, y):
            return "exit_app"
        if home.pairing_card.contains(x, y):
            return "open_pairing"
        if home.connectors_card.contains(x, y):
            return "open_connectors"
        if home.collection_card.contains(x, y):
            return "open_collection"
        return "none"

    if state.screen == "pairing":
        pairing = build_pairing_layout(width, height, paired=state.paired)
        if pairing.nav_btn.contains(x, y):
            return "go_home"
        if pairing.scan_btn.contains(x, y):
            return "open_pairing_qr"
        if pairing.unpair_btn is not None and pairing.unpair_btn.contains(x, y):
            return "unpair_confirm" if now_mono < state.unpair_confirm_until else "unpair_arm"
        return "none"

    if state.screen == "pairing_qr":
        hdr_h = _header_height(height)
        nav_btn = Rect(12, (hdr_h - 44) // 2, 108, 44)
        if nav_btn.contains(x, y):
            return "open_pairing"
        return "none"

    if state.screen == "connectors":
        conn = build_connectors_layout(width, height)
        if conn.nav_btn.contains(x, y):
            return "go_home"
        if conn.snapshot_card.contains(x, y):
            return "toggle_snapshot"
        if conn.listen_card.contains(x, y):
            return "toggle_listen"
        if conn.bottom_btn.contains(x, y):
            if not state.paired:
                return "open_pairing_qr"
            if state.connector_active:
                return "screen_off"
            return "go_home"
        return "none"

    if state.screen == "collection":
        coll = build_collection_layout(width, height)
        if coll.nav_btn.contains(x, y):
            return "go_home"
        if not state.paired:
            if coll.pair_btn.contains(x, y):
                return "open_pairing_qr"
            return "none"
        if coll.vision_btn.contains(x, y):
            return "toggle_vision"
        if coll.audio_btn.contains(x, y):
            return "toggle_audio"
        if coll.pause_btn.contains(x, y):
            return "toggle_pause"
        if coll.screen_off_btn.contains(x, y):
            return "screen_off"
        return "none"

    return "none"


def _short_host(server_url: str) -> str:
    if not server_url:
        return "未配置"
    parsed = urlsplit(server_url)
    host = parsed.netloc or server_url
    return host[:24]


def _live_tool_label(tool_name: str) -> str:
    if tool_name == "maixcam_snapshot":
        return "主动拍照"
    if tool_name == "maixcam_listen":
        return "短时收音"
    return tool_name


class MaixCanvasRenderer:
    """Render all Purin MaixCAM screens onto a MaixPy Image canvas with Chinese font support."""

    def __init__(self, image_mod: Any) -> None:
        self._image = image_mod
        self._has_cjk_font = False
        self._active_font = ""
        for candidate in FONT_CANDIDATES:
            if Path(candidate).is_file():
                try:
                    image_mod.load_font("purin_lg", candidate, size=24)
                    image_mod.load_font("purin_md", candidate, size=19)
                    image_mod.load_font("purin_sm", candidate, size=15)
                    image_mod.set_default_font("purin_md")
                    self._active_font = "purin_md"
                    self._has_cjk_font = True
                    break
                except Exception:
                    continue

    def _c(self, r: int, g: int, b: int) -> Any:
        return self._image.Color.from_rgb(r, g, b)

    def _use_font(self, name: str) -> None:
        if self._has_cjk_font and name != self._active_font:
            try:
                self._image.set_default_font(name)
                self._active_font = name
            except Exception:
                pass

    def _text_size(self, text: str, font: str = "purin_md") -> tuple[int, int]:
        self._use_font(font)
        try:
            sz = self._image.string_size(text)
            return int(sz.width()), int(sz.height())
        except Exception:
            unit = 20 if font == "purin_lg" else (16 if font == "purin_md" else 13)
            return len(text) * unit, unit

    def _draw_text(
        self,
        canvas: Any,
        x: int,
        y: int,
        text: str,
        color: Any,
        *,
        font: str = "purin_md",
    ) -> None:
        self._use_font(font)
        canvas.draw_string(int(x), int(y), text, color)

    def _draw_centered(
        self,
        canvas: Any,
        rect: Rect,
        text: str,
        color: Any,
        *,
        font: str = "purin_md",
        dy: int = 0,
    ) -> None:
        tw, th = self._text_size(text, font)
        tx = rect.x + max(4, (rect.w - tw) // 2)
        ty = rect.y + (rect.h - th) // 2 + dy
        self._draw_text(canvas, tx, ty, text, color, font=font)

    def _fill_box(
        self,
        canvas: Any,
        rect: Rect,
        fill: Any,
        border: Any | None = None,
        border_w: int = 2,
    ) -> None:
        canvas.draw_rect(rect.x, rect.y, rect.w, rect.h, fill, thickness=-1)
        if border is not None:
            canvas.draw_rect(rect.x, rect.y, rect.w, rect.h, border, thickness=border_w)

    def _draw_circle_safe(
        self, canvas: Any, cx: int, cy: int, r: int, color: Any, thickness: int = -1
    ) -> None:
        try:
            canvas.draw_circle(cx, cy, r, color, thickness=thickness)
        except TypeError:
            try:
                canvas.draw_circle(cx, cy, r, color, thickness)
            except Exception:
                canvas.draw_rect(cx - r, cy - r, r * 2, r * 2, color, thickness=thickness)

    def _draw_switch(self, canvas: Any, x: int, y: int, checked: bool) -> None:
        w, h = 68, 36
        track = self._c(234, 88, 12) if checked else self._c(63, 63, 70)
        border = self._c(251, 146, 60) if checked else self._c(82, 82, 91)
        self._fill_box(canvas, Rect(x, y, w, h), track, border, border_w=1)
        knob_w = 28
        knob_x = x + w - knob_w - 4 if checked else x + 4
        self._fill_box(canvas, Rect(knob_x, y + 4, knob_w, h - 8), self._c(250, 250, 250))

    def _draw_header(
        self,
        canvas: Any,
        width: int,
        height: int,
        *,
        nav_label: str,
        title: str,
        badge_text: str = "",
        badge_rgb: tuple[int, int, int] = (161, 161, 170),
        badge_bg: tuple[int, int, int] = (39, 39, 42),
    ) -> Rect:
        hdr_h = _header_height(height)
        canvas.draw_rect(0, 0, width, hdr_h, self._c(24, 24, 27), thickness=-1)
        canvas.draw_line(0, hdr_h - 1, width, hdr_h - 1, self._c(39, 39, 42), 1)
        nav_rect = Rect(12, (hdr_h - 44) // 2, 108, 44)
        self._fill_box(canvas, nav_rect, self._c(39, 39, 42), self._c(63, 63, 70), border_w=1)
        self._draw_centered(canvas, nav_rect, nav_label, self._c(244, 244, 245), font="purin_md")

        _, th = self._text_size(title, "purin_lg")
        self._draw_text(
            canvas,
            nav_rect.x + nav_rect.w + 16,
            (hdr_h - th) // 2,
            title,
            self._c(250, 250, 250),
            font="purin_lg",
        )
        if badge_text:
            bw, _ = self._text_size(badge_text, "purin_sm")
            pill_w = bw + 24
            pill = Rect(width - pill_w - 16, (hdr_h - 32) // 2, pill_w, 32)
            self._fill_box(canvas, pill, self._c(*badge_bg))
            self._draw_centered(canvas, pill, badge_text, self._c(*badge_rgb), font="purin_sm")
        return nav_rect

    def _draw_qr_icon(self, canvas: Any, cx: int, cy: int) -> None:
        badge = Rect(cx - 36, cy - 36, 72, 72)
        self._fill_box(canvas, badge, self._c(43, 24, 16), self._c(249, 115, 22), border_w=2)
        accent = self._c(251, 146, 60)
        dark = self._c(43, 24, 16)
        for fx, fy in ((cx - 22, cy - 22), (cx + 6, cy - 22), (cx - 22, cy + 6)):
            canvas.draw_rect(fx, fy, 16, 16, accent, thickness=-1)
            canvas.draw_rect(fx + 3, fy + 3, 10, 10, dark, thickness=-1)
            canvas.draw_rect(fx + 5, fy + 5, 6, 6, accent, thickness=-1)
        for dx, dy in ((6, 6), (14, 6), (6, 14), (14, 14), (10, 10)):
            canvas.draw_rect(cx + dx, cy + dy, 5, 5, accent, thickness=-1)

    def _draw_plug_icon(self, canvas: Any, cx: int, cy: int) -> None:
        badge = Rect(cx - 36, cy - 36, 72, 72)
        self._fill_box(canvas, badge, self._c(15, 35, 48), self._c(56, 189, 248), border_w=2)
        sky = self._c(125, 211, 252)
        # Prongs
        canvas.draw_rect(cx - 12, cy - 22, 5, 12, sky, thickness=-1)
        canvas.draw_rect(cx + 7, cy - 22, 5, 12, sky, thickness=-1)
        # Plug collar & body
        canvas.draw_rect(cx - 18, cy - 10, 36, 6, sky, thickness=-1)
        canvas.draw_rect(cx - 14, cy - 4, 28, 16, sky, thickness=-1)
        # Cord
        canvas.draw_rect(cx - 3, cy + 12, 6, 12, sky, thickness=-1)

    def _draw_eye_sensor_icon(self, canvas: Any, cx: int, cy: int) -> None:
        badge = Rect(cx - 36, cy - 36, 72, 72)
        self._fill_box(canvas, badge, self._c(13, 40, 32), self._c(52, 211, 153), border_w=2)
        mint = self._c(110, 231, 183)
        # Camera frame
        canvas.draw_rect(cx - 22, cy - 15, 44, 32, mint, thickness=2)
        canvas.draw_rect(cx - 9, cy - 20, 18, 6, mint, thickness=-1)
        # Lens ring & iris
        self._draw_circle_safe(canvas, cx, cy + 1, 10, mint, thickness=2)
        self._draw_circle_safe(canvas, cx, cy + 1, 4, mint, thickness=-1)
        canvas.draw_rect(cx + 13, cy - 10, 4, 4, self._c(249, 115, 22), thickness=-1)

    def render(self, state: AppUiState, width: int, height: int, frame: Any = None) -> Any:
        if state.screen == "home":
            return self._render_home(state, width, height)
        if state.screen == "pairing":
            return self._render_pairing(state, width, height)
        if state.screen == "pairing_qr":
            return self._render_pairing_qr(state, width, height, frame)
        if state.screen == "connectors":
            return self._render_connectors(state, width, height)
        return self._render_collection(state, width, height, frame)

    def _render_home(self, state: AppUiState, width: int, height: int) -> Any:
        canvas = self._image.Image(width, height)
        canvas.draw_rect(0, 0, width, height, self._c(18, 18, 21), thickness=-1)
        home = build_home_layout(width, height)

        self._draw_header(
            canvas,
            width,
            height,
            nav_label="< 退出",
            title="Purin 空间感知",
            badge_text="已配对" if state.paired else "未配对",
            badge_rgb=(52, 211, 153) if state.paired else (251, 191, 36),
            badge_bg=(13, 45, 34) if state.paired else (69, 26, 3),
        )

        enabled_conn = int(state.allow_snapshot) + int(
            state.allow_listen and state.audio_hw_enabled
        )
        vis_on = state.collect_vision
        aud_on = state.collect_audio and state.audio_hw_enabled
        if vis_on and aud_on:
            coll_badge = "视觉 + 语音"
        elif vis_on:
            coll_badge = "仅视觉驻留"
        elif aud_on:
            coll_badge = "仅环境语音"
        else:
            coll_badge = "已关闭"

        cards = (
            (
                home.pairing_card,
                self._draw_qr_icon,
                "设备配对",
                "已连接" if state.paired else "未配对",
                (52, 211, 153) if state.paired else (251, 191, 36),
                (13, 45, 34) if state.paired else (69, 26, 3),
                _short_host(state.server_url) if state.paired else "点击扫码绑定",
                (249, 115, 22),
            ),
            (
                home.connectors_card,
                self._draw_plug_icon,
                "连接器",
                f"已开 {enabled_conn}/2" if enabled_conn else "默认关闭",
                (125, 211, 252) if enabled_conn else (161, 161, 170),
                (12, 54, 78) if enabled_conn else (39, 39, 42),
                "主动拍照 · 短时收音",
                (56, 189, 248),
            ),
            (
                home.collection_card,
                self._draw_eye_sensor_icon,
                "信息采集",
                coll_badge,
                (52, 211, 153) if (vis_on or aud_on) else (161, 161, 170),
                (13, 45, 34) if (vis_on or aud_on) else (39, 39, 42),
                f"待传队列: {state.metrics.pending_uploads}"
                if state.metrics.pending_uploads > 0
                else "实时取景 · 空间感知",
                (52, 211, 153),
            ),
        )

        for rect, icon_fn, title, pill_txt, pill_fg, pill_bg, sub_txt, border_rgb in cards:
            self._fill_box(
                canvas,
                rect,
                self._c(28, 28, 33),
                self._c(*border_rgb),
                border_w=1,
            )
            cx = rect.x + rect.w // 2
            icon_cy = rect.y + max(58, round(rect.h * 0.24))
            icon_fn(canvas, cx, icon_cy)

            title_rect = Rect(rect.x + 6, icon_cy + 46, rect.w - 12, 34)
            self._draw_centered(canvas, title_rect, title, self._c(250, 250, 250), font="purin_lg")

            pw, _ = self._text_size(pill_txt, "purin_sm")
            pill_w = min(rect.w - 20, pw + 22)
            pill_rect = Rect(cx - pill_w // 2, title_rect.y + 42, pill_w, 30)
            self._fill_box(canvas, pill_rect, self._c(*pill_bg))
            self._draw_centered(canvas, pill_rect, pill_txt, self._c(*pill_fg), font="purin_sm")

            sub_rect = Rect(rect.x + 6, rect.y + rect.h - 42, rect.w - 12, 26)
            self._draw_centered(canvas, sub_rect, sub_txt, self._c(161, 161, 170), font="purin_sm")

        footer_y = height - max(40, round(height * 0.09))
        self._draw_text(
            canvas,
            20,
            footer_y,
            "传感器待机中（相机与麦克风未开启） · 点击卡片进入功能",
            self._c(113, 113, 122),
            font="purin_sm",
        )
        return canvas

    def _render_pairing(self, state: AppUiState, width: int, height: int) -> Any:
        canvas = self._image.Image(width, height)
        canvas.draw_rect(0, 0, width, height, self._c(18, 18, 21), thickness=-1)
        layout = build_pairing_layout(width, height, paired=state.paired)

        self._draw_header(
            canvas,
            width,
            height,
            nav_label="< 返回",
            title="设备配对",
            badge_text="已配对" if state.paired else "未配对",
            badge_rgb=(52, 211, 153) if state.paired else (251, 191, 36),
            badge_bg=(13, 45, 34) if state.paired else (69, 26, 3),
        )

        card = layout.info_card
        self._fill_box(canvas, card, self._c(28, 28, 33), self._c(46, 46, 54), border_w=1)
        rows = (
            ("配对状态", "已连接服务端" if state.paired else "未配对"),
            ("设备名称", state.device_name or "MaixCAM Pro"),
            ("服务地址", state.server_url if state.paired else "未配置"),
            ("设备 ID", state.device_id if state.paired else "未生成"),
        )
        row_h = card.h // len(rows)
        for idx, (label, val) in enumerate(rows):
            ry = card.y + idx * row_h
            if idx > 0:
                canvas.draw_line(
                    card.x + 16, ry, card.x + card.w - 16, ry, self._c(42, 42, 48), 1
                )
            _, lh = self._text_size(label, "purin_md")
            self._draw_text(
                canvas,
                card.x + 20,
                ry + (row_h - lh) // 2,
                label,
                self._c(161, 161, 170),
                font="purin_md",
            )
            val_text = val[:34]
            vw, vh = self._text_size(val_text, "purin_md")
            val_color = (
                self._c(52, 211, 153)
                if (idx == 0 and state.paired)
                else self._c(244, 244, 245)
            )
            self._draw_text(
                canvas,
                max(card.x + 132, card.x + card.w - vw - 20),
                ry + (row_h - vh) // 2,
                val_text,
                val_color,
                font="purin_md",
            )

        if state.feedback:
            fb_y = card.y + card.h + 10
            fb_color = self._c(248, 113, 113) if state.feedback_error else self._c(52, 211, 153)
            self._draw_text(
                canvas, card.x + 4, fb_y, state.feedback[:44], fb_color, font="purin_sm"
            )

        scan_label = "重新扫码配对" if state.paired else "扫码配对"
        self._fill_box(canvas, layout.scan_btn, self._c(234, 88, 12))
        self._draw_centered(
            canvas, layout.scan_btn, scan_label, self._c(255, 255, 255), font="purin_md"
        )

        if layout.unpair_btn is not None:
            armed = state.unpair_confirm_until > 0
            bg = self._c(185, 28, 28) if armed else self._c(39, 39, 42)
            border = self._c(248, 113, 113) if armed else self._c(82, 82, 91)
            txt = "再次点击确认解除" if armed else "解除配对"
            self._fill_box(canvas, layout.unpair_btn, bg, border, border_w=1)
            self._draw_centered(
                canvas, layout.unpair_btn, txt, self._c(250, 250, 250), font="purin_md"
            )
        return canvas

    def _render_pairing_qr(
        self, state: AppUiState, width: int, height: int, frame: Any
    ) -> Any:
        if frame is not None:
            canvas = frame.copy()
            if canvas.width() != width or canvas.height() != height:
                canvas = canvas.resize(width, height)
        else:
            canvas = self._image.Image(width, height)
            canvas.draw_rect(0, 0, width, height, self._c(18, 18, 21), thickness=-1)

        self._draw_header(canvas, width, height, nav_label="< 返回", title="扫码配对")

        box = min(width, height) // 2
        bx, by = (width - box) // 2, (height - box) // 2
        orange = self._c(249, 115, 22)
        canvas.draw_rect(bx, by, box, box, orange, thickness=2)
        corner = 24
        for cx, cy, sx, sy in (
            (bx, by, 1, 1),
            (bx + box, by, -1, 1),
            (bx, by + box, 1, -1),
            (bx + box, by + box, -1, -1),
        ):
            canvas.draw_line(cx, cy, cx + sx * corner, cy, orange, 4)
            canvas.draw_line(cx, cy, cx, cy + sy * corner, orange, 4)

        bar_h = 52
        bar = Rect(0, height - bar_h, width, bar_h)
        canvas.draw_rect(bar.x, bar.y, bar.w, bar.h, self._c(24, 24, 27), thickness=-1)
        self._draw_centered(
            canvas, bar, state.qr_hint[:42], self._c(228, 228, 231), font="purin_sm"
        )
        return canvas

    def _render_connectors(self, state: AppUiState, width: int, height: int) -> Any:
        canvas = self._image.Image(width, height)
        canvas.draw_rect(0, 0, width, height, self._c(18, 18, 21), thickness=-1)
        layout = build_connectors_layout(width, height)

        if not state.paired:
            badge_txt, badge_fg, badge_bg = "未配对", (251, 191, 36), (69, 26, 3)
        elif state.connector_active:
            badge_txt, badge_fg, badge_bg = "在线待命", (52, 211, 153), (13, 45, 34)
        else:
            badge_txt, badge_fg, badge_bg = "未启用", (161, 161, 170), (39, 39, 42)

        self._draw_header(
            canvas,
            width,
            height,
            nav_label="< 返回",
            title="连接器",
            badge_text=badge_txt,
            badge_rgb=badge_fg,
            badge_bg=badge_bg,
        )

        items = (
            (
                layout.snapshot_card,
                "主动拍照 (maixcam_snapshot)",
                "允许主 Agent 在对话中按需拍摄一张实时照片",
                state.allow_snapshot,
            ),
            (
                layout.listen_card,
                "短时收音 (maixcam_listen)",
                "允许主 Agent 在对话中按需收音 1-10 秒并转写"
                if state.audio_hw_enabled
                else "硬件音频已在 config.json 中禁用",
                state.allow_listen and state.audio_hw_enabled,
            ),
        )
        for card, title, desc, enabled in items:
            border = self._c(234, 88, 12) if enabled else self._c(46, 46, 54)
            self._fill_box(canvas, card, self._c(28, 28, 33), border, border_w=1)
            self._draw_text(
                canvas, card.x + 20, card.y + 16, title, self._c(250, 250, 250), font="purin_md"
            )
            self._draw_text(
                canvas,
                card.x + 20,
                card.y + card.h - 34,
                desc,
                self._c(161, 161, 170),
                font="purin_sm",
            )
            self._draw_switch(
                canvas, card.x + card.w - 88, card.y + (card.h - 36) // 2, enabled
            )

        self._fill_box(
            canvas, layout.status_card, self._c(24, 24, 28), self._c(39, 39, 45), border_w=1
        )
        status_msg = state.connector_status
        if not status_msg:
            if not state.paired:
                status_msg = "开关已自动保存；请先完成设备配对以接受主 Agent 远程调用"
            elif state.connector_active:
                status_msg = "连接器在线待命中 · 主 Agent 可随时调用已开启工具"
            else:
                status_msg = "所有连接器均已关闭 · 相机与麦克风未启用"
        self._draw_centered(
            canvas, layout.status_card, status_msg[:44], self._c(212, 212, 216), font="purin_sm"
        )

        if not state.paired:
            self._fill_box(canvas, layout.bottom_btn, self._c(234, 88, 12))
            self._draw_centered(
                canvas, layout.bottom_btn, "前往扫码配对", self._c(255, 255, 255), font="purin_md"
            )
        elif state.connector_active:
            self._fill_box(
                canvas, layout.bottom_btn, self._c(39, 39, 42), self._c(82, 82, 91), border_w=1
            )
            self._draw_centered(
                canvas,
                layout.bottom_btn,
                "息屏待命（触屏唤醒）",
                self._c(244, 244, 245),
                font="purin_md",
            )
        else:
            self._fill_box(
                canvas, layout.bottom_btn, self._c(32, 32, 36), self._c(63, 63, 70), border_w=1
            )
            self._draw_centered(
                canvas, layout.bottom_btn, "返回功能首页", self._c(212, 212, 216), font="purin_md"
            )
        return canvas

    def _render_collection(
        self, state: AppUiState, width: int, height: int, frame: Any
    ) -> Any:
        layout = build_collection_layout(width, height)
        hdr_h = _header_height(height)

        if not state.paired:
            canvas = self._image.Image(width, height)
            canvas.draw_rect(0, 0, width, height, self._c(18, 18, 21), thickness=-1)
            self._draw_header(
                canvas,
                width,
                height,
                nav_label="< 返回",
                title="信息采集",
                badge_text="未配对",
                badge_rgb=(251, 191, 36),
                badge_bg=(69, 26, 3),
            )
            box = Rect(24, hdr_h + 36, width - 48, 160)
            self._fill_box(canvas, box, self._c(28, 28, 33), self._c(46, 46, 54), border_w=1)
            self._draw_centered(
                canvas,
                Rect(box.x, box.y + 26, box.w, 40),
                "尚未绑定 Purin 服务端",
                self._c(250, 250, 250),
                font="purin_lg",
            )
            self._draw_centered(
                canvas,
                Rect(box.x, box.y + 84, box.w, 36),
                "请先完成扫码配对，再启动空间驻留与语音采集",
                self._c(161, 161, 170),
                font="purin_sm",
            )
            self._fill_box(canvas, layout.pair_btn, self._c(234, 88, 12))
            self._draw_centered(
                canvas, layout.pair_btn, "前往扫码配对", self._c(255, 255, 255), font="purin_md"
            )
            return canvas

        m = state.metrics
        vis_on = state.collect_vision
        aud_on = state.collect_audio and state.audio_hw_enabled
        dock_top = layout.vision_btn.y - 8

        if frame is not None and vis_on and not m.paused:
            canvas = frame.copy()
            if canvas.width() != width or canvas.height() != height:
                canvas = canvas.resize(width, height)
            # Draw HUD-only pose boxes (never mutates raw frame uploaded to Purin)
            pose_color = self._c(52, 211, 153)
            for pose in state.poses:
                bx = int(pose.bbox[0] * width)
                by = int(pose.bbox[1] * height)
                bw = int(pose.bbox[2] * width)
                bh = int(pose.bbox[3] * height)
                if bw > 4 and bh > 4:
                    canvas.draw_rect(bx, by, bw, bh, pose_color, thickness=2)
                for kp_x, kp_y, kp_conf in pose.keypoints:
                    if kp_conf >= 0.35:
                        self._draw_circle_safe(
                            canvas, int(kp_x * width), int(kp_y * height), 3, pose_color, -1
                        )
        else:
            canvas = self._image.Image(width, height)
            canvas.draw_rect(0, 0, width, height, self._c(18, 18, 21), thickness=-1)
            mid_rect = Rect(32, hdr_h + 24, width - 64, max(90, dock_top - hdr_h - 48))
            self._fill_box(
                canvas, mid_rect, self._c(26, 26, 31), self._c(46, 46, 54), border_w=1
            )
            if m.pausing or m.paused:
                headline = "隐私暂停中"
                detail = "相机与麦克风已关闭 · 待传队列已暂停"
            elif not vis_on and aud_on:
                headline = "仅环境语音采集中"
                detail = "视觉采集已关闭 · 摄像头未开启"
            elif not vis_on and not aud_on:
                headline = "常驻采集已关闭"
                detail = "点按下方「视觉驻留」或「环境语音」即可开启"
            else:
                headline = "正在连接传感器…"
                detail = m.sensor_error or "正在初始化相机与 NPU 检测器"
            self._draw_centered(
                canvas,
                Rect(mid_rect.x, mid_rect.y + mid_rect.h // 2 - 34, mid_rect.w, 34),
                headline,
                self._c(250, 250, 250),
                font="purin_lg",
            )
            self._draw_centered(
                canvas,
                Rect(mid_rect.x, mid_rect.y + mid_rect.h // 2 + 8, mid_rect.w, 28),
                detail,
                self._c(161, 161, 170),
                font="purin_sm",
            )

        # Top header bar with live badges & counters
        canvas.draw_rect(0, 0, width, hdr_h, self._c(24, 24, 27), thickness=-1)
        self._fill_box(
            canvas, layout.nav_btn, self._c(39, 39, 42), self._c(63, 63, 70), border_w=1
        )
        self._draw_centered(
            canvas, layout.nav_btn, "< 返回", self._c(244, 244, 245), font="purin_md"
        )

        if m.pausing:
            v_badge = "暂停中…"
        elif m.paused:
            v_badge = "已暂停"
        elif not vis_on:
            v_badge = "视觉关"
        elif m.person_present:
            v_badge = "有人驻留"
        else:
            v_badge = "空闲守望"

        if m.paused or not aud_on:
            a_badge = "语音关"
        elif m.recording_speech:
            a_badge = "语音录制"
        elif m.music_suppressed or m.ambient_audio == "music":
            a_badge = "音乐抑制"
        else:
            a_badge = "安静监听"

        info_x = layout.nav_btn.x + layout.nav_btn.w + 14
        self._draw_text(
            canvas,
            info_x,
            7,
            f"[{v_badge}]  音频: {a_badge}",
            self._c(250, 250, 250),
            font="purin_md",
        )
        if m.live_capture:
            sub = f"主 Agent 调用: {_live_tool_label(m.live_capture)}"
        elif m.sensor_error or m.last_error:
            sub = f"提示: {m.sensor_error or m.last_error}"
        else:
            sub = f"驻留:{m.sent_spans}  语音:{m.sent_audio}  待传:{m.pending_uploads}"
        self._draw_text(
            canvas, info_x, hdr_h - 24, sub[:46], self._c(161, 161, 170), font="purin_sm"
        )

        # Bottom dock panel
        canvas.draw_rect(
            0, dock_top, width, height - dock_top, self._c(20, 20, 24), thickness=-1
        )
        canvas.draw_line(0, dock_top, width, dock_top, self._c(42, 42, 48), 1)

        vis_bg = self._c(15, 52, 39) if vis_on else self._c(36, 36, 41)
        vis_bd = self._c(52, 211, 153) if vis_on else self._c(70, 70, 78)
        self._fill_box(canvas, layout.vision_btn, vis_bg, vis_bd, border_w=1)
        self._draw_centered(
            canvas,
            layout.vision_btn,
            "视觉驻留: 开启" if vis_on else "视觉驻留: 关闭",
            self._c(167, 243, 208) if vis_on else self._c(161, 161, 170),
            font="purin_md",
        )

        aud_bg = self._c(15, 52, 39) if aud_on else self._c(36, 36, 41)
        aud_bd = self._c(52, 211, 153) if aud_on else self._c(70, 70, 78)
        self._fill_box(canvas, layout.audio_btn, aud_bg, aud_bd, border_w=1)
        self._draw_centered(
            canvas,
            layout.audio_btn,
            "环境语音: 开启" if aud_on else "环境语音: 关闭",
            self._c(167, 243, 208) if aud_on else self._c(161, 161, 170),
            font="purin_md",
        )

        pause_bg = self._c(234, 88, 12) if m.paused else self._c(43, 27, 18)
        pause_bd = self._c(251, 146, 60) if m.paused else self._c(194, 65, 12)
        pause_fg = self._c(255, 255, 255) if m.paused else self._c(251, 146, 60)
        self._fill_box(canvas, layout.pause_btn, pause_bg, pause_bd, border_w=1)
        self._draw_centered(
            canvas,
            layout.pause_btn,
            "恢复采集" if m.paused else "隐私暂停",
            pause_fg,
            font="purin_md",
        )

        self._fill_box(
            canvas, layout.screen_off_btn, self._c(39, 39, 42), self._c(70, 70, 78), border_w=1
        )
        self._draw_centered(
            canvas,
            layout.screen_off_btn,
            "息屏运行",
            self._c(228, 228, 231),
            font="purin_md",
        )
        return canvas
