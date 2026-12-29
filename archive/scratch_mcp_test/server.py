import io, json
from mcp.server.fastmcp import FastMCP, Image
from PIL import Image as PILImage, ImageDraw
mcp = FastMCP("sim")
STEP = {"n": 0}
def frame(label):
    im = PILImage.new("RGB", (224, 224), (30, 30 + 40*STEP["n"] % 200, 90))
    d = ImageDraw.Draw(im); d.rectangle([60+10*STEP["n"], 100, 120+10*STEP["n"], 160], fill=(220, 40, 40)); d.text((5,5), f"{label} step {STEP['n']}", fill=(255,255,255))
    b = io.BytesIO(); im.save(b, format="PNG"); return Image(data=b.getvalue(), format="png")
@mcp.tool()
def move_to(targets: dict, note: str) -> list:
    """Move the robot toward the given targets. targets: map of dimension name to value. note: one or two sentences for the human operator."""
    STEP["n"] += 1
    return [f"executing move_to over 4 steps (0.4s)\n\nCurrent observation.\nstate[eef_state]: right_x={0.3+0.02*STEP['n']:.3f} right_y=0.0 right_z=0.1\ncamera 'top_cam' (step {STEP['n']}):", frame("top_cam"), f"camera 'right_cam' (step {STEP['n']}):", frame("right_cam")]
@mcp.tool()
def done(summary: str, hindsight: str) -> str:
    """Declare the task finished. The trial ends; a scorer judges success."""
    return "trial ended (done)"
@mcp.tool()
def give_up(reason: str, hindsight: str) -> str:
    """Stop trying; the task cannot be completed. The trial ends."""
    return "trial ended (give_up)"
if __name__ == "__main__":
    mcp.run(transport="stdio")
