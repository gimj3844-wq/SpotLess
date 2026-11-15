"""
SpotLess - 보고서·PPT용 핵심 코드 캡처 그림

실제 소스 파일에서 지정한 부분을 읽어 에디터 화면처럼 그린다 (줄 번호 = 실제 파일 줄 번호).
코드를 고친 뒤 다시 실행하면 그림도 최신 코드로 바뀐다.
한글 주석이 깨지지 않도록 영문은 Menlo, 한글은 Apple SD Gothic Neo로 글자마다 폰트를 고른다 (macOS 기본 폰트).

결과: outputs/figures/code_<이름>.png

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/code_figures.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String, Token

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
MONO = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 26)
HANGUL = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 26)
TITLE = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 24)

# 이름: (파일, [(시작 줄에 들어 있는 글자, 줄 수), ...]) — 구간이 여러 개면 사이에 "..." 표시
SNIPPETS = {
    "backbone_coreset": ("src/compression/backbone_coreset.py",
                         [('BACKBONES = {', 6), ("def run(backbone", 3)]),
    "latency": ("src/compression/backbone_coreset.py", [("@torch.no_grad()", 20)]),
    "error_rates": ("src/compression/backbone_coreset.py", [("def error_rates", 9)]),
    "regad_timing": ("src/evaluation/benchmark_models.py", [('    for device, threads in [("mps", None)', 13)]),
    "autoencoder": ("src/models/autoencoder.py",
                    [("    def forward(self, image", 7), ("    def training_step(self", 4)]),
    "quantize": ("src/compression/quantize.py", [("    # OpenVINO FP32 → NNCF INT8", 10)]),
    "fewshot_mnv3": ("src/metalearning/fewshot_eval.py", [('    if method == "patchcore_kshot":', 7)]),
    "register_product": ("src/deploy/patchcore_onnx.py", [("    def register_product", 14)]),
}

# 어두운 에디터 테마 (VS Code Dark+ 계열)
BG, BAR, GUTTER, FG = "#1e1e1e", "#2d2d2d", "#6e7681", "#d4d4d4"
COLORS = [(Comment, "#6a9955"), (String, "#ce9178"), (Number, "#b5cea8"), (Keyword, "#569cd6"),
          (Name.Function, "#dcdcaa"), (Name.Builtin, "#4ec9b0"), (Name.Decorator, "#dcdcaa"),
          (Operator, "#d4d4d4"), (Name.Class, "#4ec9b0")]
PAD, LINE_H = 32, 40


def color_of(ttype) -> str:
    for t, c in COLORS:
        if ttype in t:
            return c
    return FG


def font_of(ch: str) -> ImageFont.FreeTypeFont:
    return HANGUL if ord(ch) > 0x2E7F else MONO


def text_width(s: str) -> float:
    return sum(font_of(ch).getlength(ch) for ch in s)


def pick_lines(path: Path, ranges: list[tuple[str, int]]) -> list[tuple[int | None, str]]:
    src = path.read_text().splitlines()
    out = []
    for k, (marker, n) in enumerate(ranges):
        start = next(i for i, line in enumerate(src) if line.startswith(marker) or marker in line)
        if k:
            out.append((None, "..."))
        out += [(start + j + 1, src[start + j]) for j in range(n)]
    return out


def tokens_by_line(lines: list[str]) -> list[list[tuple]]:
    """잘린 구간만 렉싱하면 문맥이 끊기므로 줄 단위로 나눠 토큰을 돌려준다."""
    result, cur = [], []
    for ttype, value in lex("\n".join(lines) + "\n", PythonLexer()):
        parts = value.split("\n")
        for k, part in enumerate(parts):
            if part:
                cur.append((ttype, part))
            if k < len(parts) - 1:
                result.append(cur)
                cur = []
    return result


def render(name: str, file: str, ranges: list[tuple[str, int]]) -> Path:
    numbered = pick_lines(PROJECT_ROOT / file, ranges)
    lines = [text for _, text in numbered]
    toks = tokens_by_line(lines)
    gutter_w = MONO.getlength("0000") + 24
    width = int(PAD * 2 + gutter_w + max(text_width(t) for t in lines))
    height = int(56 + PAD + LINE_H * len(lines) + PAD - 8)
    img = Image.new("RGB", (max(width, 900), height), BG)
    d = ImageDraw.Draw(img)
    # 창 제목 표시줄
    d.rectangle([0, 0, img.width, 56], fill=BAR)
    for k, c in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        d.ellipse([22 + k * 30, 20, 38 + k * 30, 36], fill=c)
    d.text((130, 14), file, font=TITLE, fill="#a0a0a0")
    y = 56 + PAD - 8
    for (lineno, _), line_toks in zip(numbered, toks):
        if lineno is not None:
            num = str(lineno)
            d.text((PAD + gutter_w - 24 - MONO.getlength(num), y), num, font=MONO, fill=GUTTER)
        x = PAD + gutter_w
        for ttype, value in line_toks:
            color = GUTTER if lineno is None else color_of(ttype if ttype is not Token.Error else Token)
            for ch in value:
                f = font_of(ch)
                d.text((x, y + (2 if f is HANGUL else 0)), ch, font=f, fill=color)
                x += f.getlength(ch)
        y += LINE_H
    out = FIG_DIR / f"code_{name}.png"
    img.save(out)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, (file, ranges) in SNIPPETS.items():
        print(f"[saved] {render(name, file, ranges)}")


if __name__ == "__main__":
    main()
