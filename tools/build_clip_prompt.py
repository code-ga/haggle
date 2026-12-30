import numpy as np
import open_clip
import torch

FOCUSED = [
    # Coding & docs
    "a screenshot of a code editor or IDE",
    "a terminal window with command line output or logs",
    "technical documentation, API docs, or a GitHub pull request",
    "a programming tutorial or debugging session",
    # Game design & 3D
    "a game engine viewport like Unity, Godot, or Unreal Editor",
    "a 3D model, mesh wireframe, or shader graph in Blender or CAD software",
    "level design, tilemaps, or sprite sheets in an editor",
    # Hardware & electronics
    "a PCB layout or schematic diagram in KiCad or EasyEDA",
    "a workbench photo of hardware assembly, soldering, or breadboarding",
    "an oscilloscope, multimeter, or microcontroller wiring",
    # Drawing & creative assets
    "digital illustration, concept art, or pixel art inside a drawing app",
    "a vector graphic, UI mockup, or Figma design canvas",
]

UNFOCUSED = [
    # Gaming (play vs. dev)
    "first-person or third-person gameplay with HUD, health bars, or scoreboards",
    "a multiplayer game lobby, matchmaking screen, or victory screen",
    # Video & streaming
    "a full-screen YouTube video, Twitch stream, or movie frame",
    "a live streamer webcam overlay with chat",
    # Social & browsing
    "a social media feed, meme image, or comment section",
    "an online shopping page or news article unrelated to building",
    "a messaging app or Discord chat conversation",
    # Away / idle
    "a person looking at their phone or away from the screen",
    "an empty desktop wallpaper, screensaver, or lock screen",
]


def text_embeddings(prompts):
    """One L2-normalised CLIP text embedding per prompt, from the same model as the video embeddings."""
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    tokens = open_clip.get_tokenizer("ViT-B-32")(prompts)
    with torch.no_grad():
        return torch.nn.functional.normalize(model.encode_text(tokens), dim=-1)


def build_clip_prompt_embeddings():
    """Build CLIP text embeddings for the focused/unfocused prompts and save to weights/prompts.npy."""
    focused_emb = text_embeddings(FOCUSED)
    unfocused_emb = text_embeddings(UNFOCUSED)
    print("focused emb shape", focused_emb.shape)
    print("unfocused emb shape", unfocused_emb.shape)
    embeddings = [focused_emb, unfocused_emb]
    return embeddings, focused_emb, unfocused_emb


def main():
    embeddings, _, _ = build_clip_prompt_embeddings()
    print(
        f"Built {len(embeddings)} category CLIP prompt embeddings which each embed shape is {[embed.shape for embed in embeddings]}"
    )

    # np.save(
    #     "weights/model/prompts.npy", embeddings
    # )  # 10 rows of 512, about 20 KB: commit it
    torch.save(embeddings, "weights/model/prompt.pt")


if __name__ == "__main__":
    main()
