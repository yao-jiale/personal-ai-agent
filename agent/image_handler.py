"""
Personal AI Agent
Image Handler

功能：
1. 图片读取
2. 图片格式验证
3. 图片大小验证
4. 图片像素验证
5. EXIF方向修正
6. 图片颜色模式统一
7. 图片本地保存
8. 返回图片元数据
"""

import io
import uuid
import warnings

from pathlib import Path

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError
)


# ==========================================
# 1. 基础配置
# ==========================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

UPLOAD_DIR = (
    PROJECT_ROOT
    / "data"
    / "uploads"
)

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
    "BMP",
    "GIF"
}


# ==========================================
# 2. 自定义异常
# ==========================================

class ImageHandlerError(Exception):
    pass


# ==========================================
# 3. 读取图片
# ==========================================

def load_image_source(source):

    if source is None:
        raise ImageHandlerError(
            "没有接收到图片。"
        )

    try:

        if isinstance(source, Image.Image):
            return source.copy()

        if isinstance(source, bytes):
            return Image.open(
                io.BytesIO(source)
            )

        if isinstance(source, io.BytesIO):
            source.seek(0)

            return Image.open(source)

        if isinstance(source, (str, Path)):

            image_path = Path(source)

            if not image_path.exists():
                raise ImageHandlerError(
                    "图片文件不存在。"
                )

            if not image_path.is_file():
                raise ImageHandlerError(
                    "上传路径不是有效文件。"
                )

            file_size = image_path.stat().st_size

            if file_size > MAX_FILE_SIZE:
                raise ImageHandlerError(
                    "图片超过10MB限制。"
                )

            return Image.open(image_path)

        raise ImageHandlerError(
            "不支持的图片输入类型。"
        )

    except ImageHandlerError:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as error:

        raise ImageHandlerError(
            f"无法读取图片：{error}"
        ) from error


# ==========================================
# 4. 验证图片
# ==========================================

def validate_image(image):

    image_format = (
        image.format or ""
    ).upper()

    if image_format not in ALLOWED_FORMATS:
        raise ImageHandlerError(
            f"不支持的图片格式：{image_format}"
        )

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ImageHandlerError(
            "图片尺寸无效。"
        )

    total_pixels = width * height

    if total_pixels > MAX_IMAGE_PIXELS:
        raise ImageHandlerError(
            "图片像素数量超过限制。"
        )

    if width < 16 or height < 16:
        raise ImageHandlerError(
            "图片尺寸过小。"
        )

    return {
        "format": image_format,
        "width": width,
        "height": height,
        "pixels": total_pixels
    }


# ==========================================
# 5. 图片标准化
# ==========================================

def normalize_image(image):

    image = ImageOps.exif_transpose(
        image
    )

    has_alpha = (
        image.mode in ("RGBA", "LA")
        or (
            image.mode == "P"
            and "transparency" in image.info
        )
    )

    if has_alpha:
        image = image.convert("RGBA")
    else:
        image = image.convert("RGB")

    return image


# ==========================================
# 6. 保存图片
# ==========================================

def save_image(image):

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    image_id = uuid.uuid4().hex

    has_alpha = image.mode == "RGBA"

    if has_alpha:

        file_name = f"{image_id}.png"

        file_path = UPLOAD_DIR / file_name

        image.save(
            file_path,
            format="PNG",
            optimize=True
        )

    else:

        file_name = f"{image_id}.jpg"

        file_path = UPLOAD_DIR / file_name

        image.save(
            file_path,
            format="JPEG",
            quality=90,
            optimize=True
        )

    return {
        "image_id": image_id,
        "file_name": file_name,
        "file_path": str(file_path)
    }


# ==========================================
# 7. 图片处理主函数
# ==========================================

def process_image(source):

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            image = load_image_source(source)

            image_info = validate_image(image)

            image = normalize_image(image)

            save_info = save_image(image)

        saved_path = Path(
            save_info["file_path"]
        )

        size_bytes = saved_path.stat().st_size

        return {
            "success": True,
            **save_info,
            "format": image_info["format"],
            "width": image.width,
            "height": image.height,
            "size_bytes": size_bytes,
            "message": "图片处理成功"
        }

    except (
        ImageHandlerError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError
    ) as error:

        return {
            "success": False,
            "message": str(error)
        }

    except Exception as error:

        return {
            "success": False,
            "message": f"图片处理出现异常：{error}"
        }


# ==========================================
# 8. 图片信息格式化
# ==========================================

def format_image_info(result):

    if not result.get("success"):

        return (
            "图片处理失败："
            + result.get(
                "message",
                "未知错误"
            )
        )

    size_kb = (
        result["size_bytes"] / 1024
    )

    return (
        "图片处理成功\n"
        f"文件名称：{result['file_name']}\n"
        f"图片格式：{result['format']}\n"
        f"图片宽度：{result['width']} px\n"
        f"图片高度：{result['height']} px\n"
        f"文件大小：{size_kb:.2f} KB\n"
        f"图片编号：{result['image_id']}"
    )