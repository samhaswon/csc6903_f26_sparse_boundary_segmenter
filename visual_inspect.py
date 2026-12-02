from __future__ import annotations

import time
from pathlib import Path
from random import randint
from typing import cast

import cv2
from normal_grain_merge import normal_grain_merge
import numpy as np
from PIL import Image
from PIL.Image import Image as PILImage
import torch
from torch import nn
import torch.nn.functional as F

from evaluate import load_checkpoint_model
from evaluate_dynamic_budget import select_tiles
import evaluate_recurrent as recurrent
from data import IMAGENET_MEAN, IMAGENET_STD
from model import ModelConfig, SparseBoundarySegmenter

IMAGE_SIZE: int = 1024
CHECKPOINT_DIR = "./checkpoints/"
IOU_AT: float = 0.5
USE_AMP = False
USE_RECURRENT: bool = True
MODE: str = "static"  # "edges", "positive", or "static" (existing score routing).
OUTPUT_IMAGE_SIZE: int = recurrent.OUTPUT_IMAGE_SIZE
RESOLUTION_STEPS: int = 1  # recurrent.RESOLUTION_STEPS
MAX_REFINE_FRACTION: float = recurrent.MAX_REFINE_FRACTION
TILE_BATCH_SIZE: int = recurrent.TILE_BATCH_SIZE
DEVICE: str = "cuda"
DO_COLORIZE = True
# Base inspection image
# TEST_IMAGE_PATH = "/home/samuel/da/skin_temp/todo/129550008_2859811450900833_5322782199742913477_n.jpg"
# Difficult inspection image
# TEST_IMAGE_PATH = "/home/samuel/da/skin_temp/todo/483640501_18301085443210012_5233040385170501472_n.jpg"
# TEST_IMAGE_PATH = "/home/samuel/da/skin_temp/todo/611854761_18554369425045235_751623031791014291_n.jpg"
# TEST_IMAGE_PATH = "/home/samuel/da/skin_temp/todo/586676797_18070055609600173_3515147683148975457_n.jpg"
# TEST_IMAGE_PATH = "/home/samuel/da/skin_temp/todo/639609782_18561912352038653_2203805878114156305_n.jpg"
# TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/00712.png"
# TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/0024-01.jpg"
# TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/0021-03.jpg"
# TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/0012-13.jpg"
# Obama
# TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/Official_portrait_of_Barack_Obama.jpg"
# TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/000k9gtp50b3kj06bikpg230de34c.jpg"
TEST_IMAGE_PATH = "/home/samuel/code_projects/Python_Code/skin/images/221107-barack-obama-mark-zuckerberg-jm-1126-a0e832.webp"
# DIS
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/4#Architecture#2#Bridge#2129044368_88791822d1_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/10#Frame#5#Rack#6156611713_49ebf12b1e_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/11#Furniture#13#Ladder#4483251150_6fedefecb8_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-TE1/im/4#Architecture#5#GasStation#2274063636_b99c4eba90_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-TE1/im/4#Architecture#18#WindTurbine#6834903986_2fb096a74e_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-TE4/im/4#Architecture#2#Bridge#31191108073_24890d215a_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-TE4/im/4#Architecture#19#Windmill#5875104012_6f05305918_o.jpg"
# Difficult DIS
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/1#Accessories#6#Ring#3097970069_4c2fc9fffe_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/13#Insect#6#Centipede#6985652369_db194c63ff_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/16#Music Instrument#3#MusicStand#8099392417_5e6b3b9f1c_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/18#Plant#2#Tree#37197398761_9f351fcb47_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/2#Aircraft#6#Parachute#440867008_69f554c2ce_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/7#Electrical#4#FloorLamp#5333894851_ed2508a8a3_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-VD/im/8#Electronics#9#MusicPlayer#3625361808_77143a27c2_o.jpg"
# TEST_IMAGE_PATH = "/home/samuel/ai_data/DIS5K/DIS-TE1/im/1#Accessories#4#Helmet#6024120333_62441a36ae_o.jpg"
# Cat
# TEST_IMAGE_PATH = "./example/20230607_151947.jpg"
# TEST_IMAGE_PATH = "./example/20250104_142720.jpg"
# TEST_IMAGE_PATH = "./example/IMG_1016.png"


def colorize(
        bgr_image: np.typing.NDArray[np.uint8],
        alpha_map: np.typing.NDArray[np.uint8],
        hue: int = 239,
        saturation: int = 255,
) -> np.typing.NDArray[np.uint8]:
    """
    Apply a magenta colorize effect similar to GIMP.

    The grayscale alpha_map controls how strongly the colorization is applied.
    0 leaves the pixel unchanged, 255 applies full colorization.

    :param bgr_image: Input image in BGR, uint8, shape (H, W, 3)
    :param alpha_map: Grayscale control map, uint8, shape (H, W)
    :param hue: The colorization target hue (OpenCV format-ish)
    :param saturation: The image's saturation value (uint8)
    :return: Colorized BGR image, uint8
    """
    if bgr_image.dtype != np.uint8 or alpha_map.dtype != np.uint8:
        raise ValueError("Inputs must be uint8.")
    if bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("bgr_image must have shape (H, W, 3).")
    if alpha_map.ndim != 2:
        raise ValueError("alpha_map must have shape (H, W).")
    if bgr_image.shape[:2] != alpha_map.shape:
        raise ValueError("Dimensions must match.")

    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    target_hue = hue / 2.0
    hsv[:, :, 0] = target_hue
    hsv[:, :, 1] = saturation

    colorized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    alpha = (alpha_map.astype(np.float32) / 255.0)[..., None]

    blended = (
        bgr_image.astype(np.float32) * (1.0 - alpha)
        + colorized.astype(np.float32) * alpha
    )

    return blended.clip(0, 255).astype(np.uint8)


def colorize_selected_tiles(
        bgr_image: np.typing.NDArray[np.uint8],
        semantic_mask: np.typing.NDArray[np.uint8],
        detail_mask: np.typing.NDArray[np.uint8],
) -> np.typing.NDArray[np.uint8]:
    """Colorize main-router tiles red, detail-router tiles blue, and overlap purple.

    :param bgr_image: Input image in BGR, uint8, shape (H, W, 3).
    :param semantic_mask: Main-router tile mask, uint8, shape (H, W).
    :param detail_mask: Detail-router tile mask, uint8, shape (H, W).
    :return: Colorized BGR image, uint8.
    """
    overlap_mask = cv2.bitwise_and(semantic_mask, detail_mask)
    semantic_only_mask = cv2.bitwise_and(semantic_mask, cv2.bitwise_not(detail_mask))
    detail_only_mask = cv2.bitwise_and(detail_mask, cv2.bitwise_not(semantic_mask))

    colorized = colorize(bgr_image, semantic_only_mask, hue=0, saturation=255)
    colorized = colorize(colorized, detail_only_mask, hue=240, saturation=255)
    return colorize(colorized, overlap_mask, hue=300, saturation=255)


@torch.inference_mode()
def predict_dynamic(
        model: SparseBoundarySegmenter,
        image: np.typing.NDArray[np.uint8] | PILImage,
        device: torch.device,
) -> recurrent.RecurrentPrediction:
    """Run coverage-based refinement and retain inspection outputs.

    :param model: Evaluation model with the configured core resolution.
    :param image: Original RGB image.
    :param device: Device containing the model.
    :return: Prediction, side logits, final-pass tile mask, and per-pass counts.
    """
    if IMAGE_SIZE != model.config.image_size:
        raise ValueError("IMAGE_SIZE must match the checkpoint core resolution")
    if TILE_BATCH_SIZE < 1:
        raise ValueError("TILE_BATCH_SIZE must be positive")
    tile = model.config.output_tile_size
    sizes = recurrent.resolution_sizes(
        IMAGE_SIZE, OUTPUT_IMAGE_SIZE, RESOLUTION_STEPS, tile
    ) if USE_RECURRENT else []
    pil_image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    rgb = torch.from_numpy(np.array(pil_image.convert("RGB"))).permute(2, 0, 1)
    rgb = rgb.unsqueeze(0).float().div_(255.0).to(device)
    mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = (rgb - mean) / std
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=USE_AMP):
        core = F.interpolate(rgb, IMAGE_SIZE, mode="bilinear", align_corners=False)
        features = model.encoder(core)
        side_logits, coarse, _, decoded, _ = model.decoder(
            features, tile // model.config.patch_stride
        )
        grid = IMAGE_SIZE // tile
        indices = select_tiles(coarse, grid, MODE)
        logits = F.interpolate(coarse, IMAGE_SIZE, mode="bilinear", align_corners=False)
        selected_mask = torch.zeros(1, grid * grid, dtype=torch.bool, device=device)
        selected_mask.scatter_(1, indices, True)
        selected_mask = selected_mask.view(1, grid, grid)
        if indices.numel():
            detail = model.detail_stem(core)
            corrections = logits.new_zeros(1, tile * tile, grid * grid)
            for chunk in indices.split(TILE_BATCH_SIZE, dim=1):
                patches = model._tile_corrections(detail, decoded, features[-1], coarse, chunk)
                corrections.scatter_(
                    2, chunk[:, None].expand(-1, tile * tile, -1), patches.to(corrections.dtype)
                )
            logits = logits + F.fold(corrections, IMAGE_SIZE, tile, stride=tile)
            del detail, corrections
        tile_counts = {f"selected_tiles_{IMAGE_SIZE}": indices.numel()}
        if sizes:
            semantic = model.semantic_proj(decoded)
            context = model.context_proj(features[-1])
        del features, decoded, core, coarse
        for size in sizes:
            grid = size // tile
            inherited = F.interpolate(logits, size, mode="bilinear", align_corners=False)
            indices = select_tiles(inherited, grid, MODE).flatten()
            selected_mask = torch.zeros(1, grid * grid, dtype=torch.bool, device=device)
            selected_mask[0, indices] = True
            selected_mask = selected_mask.view(1, grid, grid)
            normalized = F.interpolate(rgb, size, mode="bilinear", align_corners=False)
            logits = inherited.clone()
            for selected in indices.split(TILE_BATCH_SIZE):
                patches = recurrent.refinement_patches(
                    model, normalized, inherited, semantic, context, selected, size
                )
                corrections = model.refiner(patches, model.config.refine_halo)
                rows = torch.div(selected, grid, rounding_mode="floor")
                columns = selected.remainder(grid)
                canvas = logits.view(1, 1, grid, tile, grid, tile)
                canvas[0, 0, rows, :, columns, :] += corrections[:, 0]
            tile_counts[f"selected_tiles_{size}"] = indices.numel()
    return recurrent.RecurrentPrediction(logits, side_logits, selected_mask, tile_counts)


def inference(
        model: nn.Module,
        image: np.typing.NDArray[np.uint8] | PILImage,
        device: torch.device | str
) -> tuple[np.typing.NDArray[np.uint8], list[np.typing.NDArray[np.uint8]],
           list[np.typing.NDArray[np.uint8]],
           np.typing.NDArray[np.uint8], np.typing.NDArray[np.uint8]]:
    """
    Perform inference with SparseBoundarySegmenter.
    :param model: The SparseBoundarySegmenter instance to inference with.
    :param image: The image to segment.
    :param device: The device to use; must be the device the model is on.
    """
    if MODE not in ("edges", "positive", "static"):
        raise ValueError("MODE must be 'edges', 'positive', or 'static'")
    if MODE != "static":
        prediction = predict_dynamic(
            cast(SparseBoundarySegmenter, model), image, torch.device(device)
        )
        result = {
            "logits": prediction.logits,
            "side_logits": prediction.side_logits,
            "semantic_selected_tile_mask": prediction.selected_tile_mask,
            "detail_selected_tile_mask": torch.zeros_like(prediction.selected_tile_mask),
        }
        print("Routing: " + " ".join(
            f"{name}={count}" for name, count in prediction.tile_counts.items()
        ))
    elif USE_RECURRENT:
        pil_image = image if isinstance(image, Image.Image) else Image.fromarray(image)
        prediction = recurrent.predict_recurrent(
            cast(SparseBoundarySegmenter, model), pil_image, torch.device(device),
            core_size=IMAGE_SIZE, output_size=OUTPUT_IMAGE_SIZE, steps=RESOLUTION_STEPS,
            fraction=MAX_REFINE_FRACTION, batch_size=TILE_BATCH_SIZE, use_amp=USE_AMP,
        )
        result = {
            "logits": prediction.logits,
            "side_logits": prediction.side_logits,
            "semantic_selected_tile_mask": prediction.selected_tile_mask,
            "detail_selected_tile_mask": torch.zeros_like(prediction.selected_tile_mask),
        }
        print("Routing: " + " ".join(
            f"{name}={count}" for name, count in prediction.tile_counts.items()
        ))
    else:
        image_tensor = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1)
        image_tensor = F.interpolate(
            torch.unsqueeze(image_tensor, 0), IMAGE_SIZE, mode="bilinear").type(torch.float32)
        image_tensor = torch.divide(image_tensor, torch.max(image_tensor)).type(torch.float32)
        image_tensor = image_tensor.to(device)

        with (torch.inference_mode(),
              torch.autocast(
                  device_type=torch.device(device).type,
                  dtype=torch.float16,
                  enabled=USE_AMP)
              ):
            result = model(image_tensor)
    img_result = (result["logits"][0][0].sigmoid() > 0.5).float()
    sides = [
        np.squeeze(np.uint8((side.sigmoid() > 0.5).float().cpu().numpy() * 255))
        for side in result["side_logits"]
    ]
    output_size = result["logits"].shape[-2:]
    faithfully_resized_sides = [
        np.squeeze(
            np.uint8(
                (
                    F.interpolate(
                        side,
                        size=output_size,
                        mode="bilinear",
                        align_corners=False,
                    ).sigmoid()
                    > 0.5
                ).float().cpu().numpy()
                * 255
            )
        )
        for side in result["side_logits"]
    ]
    # img_result = torch.where(img_result > 0.5, img_result, torch.zeros_like(img_result))
    result_array = img_result.cpu().data.numpy()

    # Norm the prediction
    # re_max = np.max(result_array)
    # re_min = np.min(result_array)
    # result_array = (result_array - re_min) / (re_max - re_min)
    # result_array = np.squeeze(result_array)

    alpha_channel = np.uint8(result_array * 255)
    original_size = (
        image.size if isinstance(image, Image.Image) else (image.shape[1], image.shape[0])
    )
    alpha_channel = cv2.resize(alpha_channel, original_size, interpolation=cv2.INTER_LANCZOS4)
    alpha_channel = cv2.morphologyEx(
        alpha_channel,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )
    )
    alpha_channel = cv2.GaussianBlur(alpha_channel, (3, 3), 0)

    semantic_tile_mask = np.uint8(
        result["semantic_selected_tile_mask"][0].cpu().numpy() * 255
    )
    semantic_tile_mask = cv2.resize(
        semantic_tile_mask,
        original_size,
        interpolation=cv2.INTER_NEAREST,
    )
    detail_tile_mask = np.uint8(
        result["detail_selected_tile_mask"][0].cpu().numpy() * 255
    )
    detail_tile_mask = cv2.resize(
        detail_tile_mask,
        original_size,
        interpolation=cv2.INTER_NEAREST,
    )

    side_list_result = []
    for side in sides:
        side_list_result.append(cv2.resize(side, original_size, interpolation=cv2.INTER_NEAREST))

    faithfully_resized_side_results = []
    for side in faithfully_resized_sides:
        faithfully_resized_side_results.append(
            cv2.resize(side, original_size, interpolation=cv2.INTER_NEAREST)
        )

    return (
        alpha_channel,
        side_list_result,
        faithfully_resized_side_results,
        semantic_tile_mask,
        detail_tile_mask,
    )


def apply_texture(
        original: np.typing.NDArray[np.uint8],
        skin: np.typing.NDArray[np.uint8],
        texture: np.typing.NDArray[np.uint8],
        im_alpha: np.typing.NDArray[np.uint8]
) -> np.typing.NDArray[np.uint8]:
    """
    Apply the given texture.
    :param original: The base (original) image.
    :param skin: The skin segment to use.
    :param texture: The texture to apply.
    :param im_alpha: The alpha mask to use.
    """
    bw_masked = cv2.cvtColor(
        cv2.cvtColor(
            skin,
            cv2.COLOR_BGRA2GRAY),
        cv2.COLOR_GRAY2BGR)

    mix_layer = normal_grain_merge(
        original,
        texture,
        bw_masked,
        im_alpha
    )
    return mix_layer


def augment_and_resize_texture(
        texture: np.typing.NDArray[np.uint8],
        result_shape: tuple
) -> np.typing.NDArray[np.uint8]:
    """
    Augment and resize the given texture for use.
    :param texture: The texture to augment.
    :param result_shape: The shape of the augmented texture.
    """
    # Get the shape of the result image
    result_height, result_width = result_shape[:2]

    if randint(0, 1):
        texture = cv2.flip(texture, flipCode=randint(-1, 1))

    # Determine the orientation of the result image
    # if result_width >= result_height:
    #     orientation = 'landscape'
    #     landscape = True
    # else:
    #     orientation = 'portrait'
    landscape = result_width >= result_height

    # Calculate the scale factor to resize the texture
    scale_factor = max(result_height / texture.shape[0], result_width / texture.shape[1])

    # Augment the texture by adding flips until it exceeds the size of the result image
    while texture.shape[0] < result_height or texture.shape[1] < result_width:
        if landscape:
            # Flip the texture vertically if the result is in portrait orientation
            if result_height > texture.shape[0]:
                texture = cv2.flip(texture, 0)
        else:
            # Flip the texture horizontally if the result is in landscape orientation
            if result_width > texture.shape[1]:
                texture = cv2.flip(texture, 1)

        # Resize the texture to maintain the aspect ratio
        texture = cv2.resize(texture, None, fx=scale_factor, fy=scale_factor)

    # Crop the texture to match the size of the result image
    texture = texture[:result_height, :result_width]

    return texture


def main():
    """Main"""
    device = torch.device(DEVICE)
    model = load_checkpoint_model(Path(CHECKPOINT_DIR) / "best.pt")
    # model = load_checkpoint_model(Path(CHECKPOINT_DIR) / "prev_18_disconnect_router_loss" / "best.pt")
    model = model.to(device)
    model.eval()

    # model.config = ModelConfig(max_refine_fraction=0.25)
    # 0.125  -> 128 tiles
    # 0.1875 -> 192 tiles
    # 0.25   -> 256 tiles
    # 0.375  -> 384 tiles

    pil_image = Image.open(TEST_IMAGE_PATH)
    if pil_image.mode == "RGBA":
        pil_image = pil_image.convert(mode="RGB")
    cv_image = np.array(pil_image)
    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)

    start = time.perf_counter()
    (
        prediction,
        side_list_result,
        faithfully_resized_side_results,
        semantic_tile_mask,
        detail_tile_mask,
    ) = inference(model, image=pil_image, device=device)
    end = time.perf_counter()
    pil_image.close()
    result = np.dstack((cv_image, prediction))
    cv2.imwrite("test/result.png", result)
    cv2.imwrite("test/result_mask.png", prediction)
    side_names = ["32", "64", "128", "256"]
    for side, side_name in zip(side_list_result, side_names):
        cv2.imwrite(f"test/result_{side_name}.png", side)
    for side, side_name in zip(faithfully_resized_side_results, side_names):
        cv2.imwrite(f"test/result_{side_name}_faithfully_resized.png", side)

    if not DO_COLORIZE:
        texture_in = cv2.imread("/home/samuel/Pictures/textures/quartzite/quartzite100002258.webp")
        texture_in = augment_and_resize_texture(texture_in, cv_image.shape)
        textured = apply_texture(cv_image, result, texture_in, prediction)
        cv2.imwrite("test/visual.png", textured)
    else:
        colorized = colorize(cv_image, prediction, hue=320, saturation=255)
        cv2.imwrite("test/visual.png", colorized)

    selected_tiles_colorized = colorize_selected_tiles(
        cv_image,
        semantic_tile_mask,
        detail_tile_mask,
    )
    cv2.imwrite("test/visual_selected_tiles.png", selected_tiles_colorized)
    print(f"Inference time: {end - start:.6f}s")


if __name__ == '__main__':
    main()
