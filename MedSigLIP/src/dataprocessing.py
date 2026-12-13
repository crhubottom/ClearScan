from __future__ import annotations 


from pathlib import Path
from PIL import Image , ImageOps
from typing import List , Sequence , Tuple 


from transformers import AutoProcessor, AutoModel 
import numpy as np
import torch


"""
#For MegsigLip , the pixel ssize is 448x448 so we have to resize the images in the dataset/ parquet files to 448x448.
"""


TARGET_SIZE = 448
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5

#
def ensure_rgb(image: Image.Image) -> Image.Image:
    """
    Ensure that the input image is in RGB format.

    Args:
        image (Image.Image): The input image.

    Returns:
        Image.Image: The image in RGB format.    
    """
    
    return image.convert("RGB")

def resize(image : Image.Image, size : Tuple[int, int] = (TARGET_SIZE, TARGET_SIZE)) -> Image.Image:
 
    """ 
    Resize the input image to the a specified/target size. 
    """
    image = ensure_rgb(image)
    return image.resize(size, Image.Resampling.LANCZOS)
"""
Tile the input image into overlapping tiles of a specified size and number of tiles per dimension.
"""

def _tile_starts(length: int, tile_size: int, number_of_tiles: int) -> List[int]:
    """Return evenly spaced tile starts that cover both image boundaries."""

    if tile_size > length:
        raise ValueError("Tile size cannot be larger than the image dimension.")
    if number_of_tiles < 1:
        raise ValueError("number_of_tiles must be at least 1.")

    if number_of_tiles == 1:
        return [0]

    final_start = length - tile_size
    return [round(i * final_start / (number_of_tiles - 1)) for i in range(number_of_tiles)]




def overlapping_tiles(image: Image.Image, tile_size: int, tiles_per_dimension: int) -> List[Image.Image]:
    """
    Create overlapping tiles  to cover the input image. 

    For a 1024 x 1024 image with 448 x 448 tiles and 3 tiles per diminsion,
    starts are approximately [0, 288, 576]. Neighboring tiles overlap by
    about 148 pixels. This prevents findings at tile boundaries from being
    cut off and preserves local detail at the original pixel scale. 

    """

    image  = ensure_rgb(image)
    width, height = image.size

    x_starts = _tile_starts(width, tile_size, tiles_per_dimension)
    y_starts = _tile_starts(height, tile_size, tiles_per_dimension)

    tiles: List[Image.Image] = []
    for x in x_starts: 
        for y in y_starts:
            tiles.append(image.crop((x, y, x + tile_size, y + tile_size)))
    return tiles
                        




def global_plus_overlay(image: Image.Image, tile_size: int=  TARGET_SIZE, tiles_per_dimension: int =3 )->List[Image.Image]:
    #Generate a list of images by overlaying tiles on the original image.
    global_view = resize(image, (tile_size, tile_size))
    return [global_view] + overlapping_tiles(image, tile_size, tiles_per_dimension)



def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a 448 x 448 image to [channels, height, width] model values."""

    image = ensure_rgb(image)
    if image.size != (TARGET_SIZE, TARGET_SIZE):
        image = resize(image)
    array = np.asarray(image).astype(np.float32) / 255.0
    array = (array - IMAGE_MEAN) / IMAGE_STD
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()



class ManualMedSigLIPPreprocessor:
    def __init__(
        self,
        mode: str = "global_plus_overlay",
        tile_size: int = TARGET_SIZE,
        tiles_per_dimension: int = 3,
    ):
        self.mode = mode
        self.tile_size = tile_size
        self.tiles_per_dimension = tiles_per_dimension

    def make_views(self, image: Image.Image) -> List[Image.Image]:
        if self.mode == "global":
            return [resize(image, (self.tile_size, self.tile_size))]
        if self.mode == "tiles":
            return overlapping_tiles(image, self.tile_size, self.tiles_per_dimension)
        if self.mode == "global_plus_overlay":
            return global_plus_overlay(
                image, self.tile_size, self.tiles_per_dimension
            )
        raise ValueError("mode must be global, tiles, or global_plus_overlay")

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return torch.stack([image_to_tensor(view) for view in self.make_views(image)])


def collate_images(batch: Sequence[dict]) -> dict:
    """Create [batch, views, channels, height, width] model inputs."""

    images = [item["image"] for item in batch]
    if len({image.shape[0] for image in images}) != 1:
        raise ValueError("Every sample must create the same number of views")
    return {
        "pixel_values": torch.stack(images),
        "labels": torch.stack([item["labels"] for item in batch]),
        "indices": [item["index"] for item in batch],
    }






















































































































































































































