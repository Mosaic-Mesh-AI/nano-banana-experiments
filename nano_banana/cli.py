#!/usr/bin/env python3
"""CLI tool for Google's Nano Banana family of Gemini image models."""

import io
import os
import json
import click
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from PIL.PngImagePlugin import PngInfo

# Load environment variables
load_dotenv()

# Default output directory
OUTPUT_DIR = Path("output")

# Log file for generation history
LOG_FILE = OUTPUT_DIR / "generation_log.json"

# 4K and 8K images can take several minutes
REQUEST_TIMEOUT_MS = 600_000

BASIC_RATIOS = ('1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9')
ALL_RATIOS = BASIC_RATIOS + ('1:4', '4:1', '1:8', '8:1')


@dataclass(frozen=True)
class ImageModel:
    """An image model's API ID, supported settings and prices (USD per 1M tokens)."""

    id: str
    label: str
    input_price: float
    text_price: float  # text and thinking output
    image_price: float  # image output
    sizes: tuple = ('1K',)
    ratios: tuple | None = ALL_RATIOS  # None: not documented, so let the API decide
    thinking: tuple = ()  # empty: thinking level can't be set
    transparent: bool = False
    fixed_size: bool = False  # True: the API takes no image_size
    api_version: str | None = None  # None: the SDK's default
    warning: str | None = None


MODELS = {
    'nb3': ImageModel(
        id='gemini-nano-banana-3', label='Nano Banana 3',
        input_price=1.50, text_price=7.50, image_price=30.00,
        sizes=('1K', '2K', '4K', '8K'),
        thinking=('minimal', 'medium', 'high'),
        transparent=True,
        api_version='v1beta',  # transparent backgrounds are rejected on v1
    ),
    'nb2.1': ImageModel(
        id='gemini-nano-banana-2.1', label='Nano Banana 2.1',
        input_price=1.50, text_price=7.50, image_price=30.00,
        sizes=('1K', '2K', '4K'),
        thinking=('minimal', 'medium', 'high'),
    ),
    'lite': ImageModel(
        id='gemini-3.1-flash-lite-image', label='Nano Banana 2 Lite',
        input_price=0.25, text_price=1.50, image_price=30.00,
        ratios=None,
        thinking=('minimal', 'high'),
    ),
    'pro': ImageModel(
        id='gemini-3-pro-image', label='Nano Banana Pro',
        input_price=2.00, text_price=12.00, image_price=120.00,
        sizes=('1K', '2K', '4K'),
        ratios=BASIC_RATIOS,
    ),
    'nb2': ImageModel(
        id='gemini-3.1-flash-image', label='Nano Banana 2',
        input_price=0.50, text_price=3.00, image_price=60.00,
        sizes=('0.5K', '1K', '2K', '4K'),
        thinking=('minimal', 'high'),
        warning='Google has deprecated this model (no shutdown date yet). Consider --model nb3.',
    ),
    'nb1': ImageModel(
        id='gemini-2.5-flash-image', label='Nano Banana (original)',
        input_price=0.30, text_price=2.50, image_price=30.00,
        ratios=BASIC_RATIOS,
        fixed_size=True,
        warning='Google may shut this model down from March 15, 2027. Consider --model lite or nb3.',
    ),
}

DEFAULT_MODEL = 'nb3'

# Earlier --model values, kept working
MODEL_ALIASES = {'3': 'pro', '3.1': 'nb2', '2': 'nb1'}

# The API's name for a size, where it differs from ours
API_SIZES = {'0.5K': '512'}


def log_generation(prompt, output_path, model, resolution, image_path=None, reference_paths=None, cost_info=None, extra=None):
    """Log generation details to JSON file."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load existing log or create new one
    log_entries = []
    if LOG_FILE.exists():
        try:
            with open(LOG_FILE, 'r') as f:
                log_entries = json.load(f)
        except json.JSONDecodeError:
            log_entries = []

    # Create new entry
    entry = {
        "timestamp": datetime.now().isoformat(),
        "prompt": prompt,
        "output_file": str(output_path),
        "model": model,
        "resolution": resolution,
        "input_image": str(image_path) if image_path else None,
        "reference_images": [str(p) for p in reference_paths] if reference_paths else [],
    }

    if extra:
        entry.update(extra)

    # Add cost information if available
    if cost_info:
        entry["cost"] = cost_info

    log_entries.append(entry)

    # Save updated log
    with open(LOG_FILE, 'w') as f:
        json.dump(log_entries, f, indent=2)

    return entry


def build_config(model, resolution, aspect_ratio=None, thinking=None, transparent=False):
    """Build the API request settings, rejecting anything the model doesn't support."""
    spec = MODELS[model]

    if resolution not in spec.sizes:
        raise click.UsageError(f"{spec.label} doesn't support {resolution}. Choose from: {', '.join(spec.sizes)}.")
    if aspect_ratio and spec.ratios and aspect_ratio not in spec.ratios:
        raise click.UsageError(f"{spec.label} doesn't support {aspect_ratio}. Choose from: {', '.join(spec.ratios)}.")
    if thinking and thinking not in spec.thinking:
        choices = f"Choose from: {', '.join(spec.thinking)}." if spec.thinking else "Leave --thinking out."
        raise click.UsageError(f"{spec.label} doesn't support --thinking {thinking}. {choices}")
    if transparent and not spec.transparent:
        raise click.UsageError(f"{spec.label} doesn't support --transparent. Use --model nb3.")

    image_config = types.ImageConfig(
        image_size=None if spec.fixed_size else API_SIZES.get(resolution, resolution),
        aspect_ratio=aspect_ratio,
        background='transparent' if transparent else None,
    )
    return types.GenerateContentConfig(
        response_modalities=['IMAGE'],
        image_config=image_config,
        thinking_config=types.ThinkingConfig(thinking_level=thinking.upper()) if thinking else None,
    )


def calculate_cost(spec, usage):
    """Calculate the cost of a request from the token counts the API returned."""
    input_tokens = (usage.prompt_token_count or 0) + (usage.tool_use_prompt_token_count or 0)
    output_tokens = usage.candidates_token_count or 0
    thinking_tokens = usage.thoughts_token_count or 0

    details = usage.candidates_tokens_details
    if details:
        image_tokens = sum(d.token_count or 0 for d in details if d.modality == types.MediaModality.IMAGE)
    else:
        # No breakdown: count it all as image tokens, the higher price
        image_tokens = output_tokens
    text_tokens = max(output_tokens - image_tokens, 0)

    input_cost = input_tokens * spec.input_price / 1_000_000
    image_cost = image_tokens * spec.image_price / 1_000_000
    thinking_cost = (text_tokens + thinking_tokens) * spec.text_price / 1_000_000
    return {
        "input_cost": input_cost,
        "output_cost": image_cost + thinking_cost,
        "image_cost": image_cost,
        "text_and_thinking_cost": thinking_cost,
        "total_cost": input_cost + image_cost + thinking_cost,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "image_tokens": image_tokens,
        "text_tokens": text_tokens,
        "thinking_tokens": thinking_tokens,
    }


def resolve_output_path(output, model, resolution):
    """Work out where to save, creating folders as needed."""
    now = datetime.now()
    date_dir = OUTPUT_DIR / now.strftime("%Y-%m-%d")
    if output is None:
        path = date_dir / f"generated_{model}_{resolution}_{now.strftime('%Y%m%d_%H%M%S')}.png"
    else:
        path = Path(output).expanduser()
        # Relative paths go in the date directory
        if not path.is_absolute():
            path = date_dir / path

    # Check the format before paying for an image we couldn't save
    if path.suffix.lower() not in Image.registered_extensions():
        raise click.UsageError(f"Can't save to '{path.name}': use a .png or .jpg filename.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_image(image_bytes, path, metadata, quality):
    """Save an image with embedded metadata and return its pixel size."""
    pil_image = Image.open(io.BytesIO(image_bytes))

    if path.suffix.lower() in ('.jpg', '.jpeg'):
        # JPEG doesn't support transparency, so put any on a white background
        if pil_image.mode in ('RGBA', 'LA', 'P'):
            pil_image = pil_image.convert('RGBA')
            background = Image.new('RGB', pil_image.size, (255, 255, 255))
            background.paste(pil_image, mask=pil_image.getchannel('A'))
            pil_image = background
        elif pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        pil_image.save(path, format='JPEG', quality=quality, optimize=True, comment=json.dumps(metadata))
        click.echo(f"\nJPEG image saved to: {path} ({pil_image.width}x{pil_image.height}, quality: {quality})")
    else:
        png_metadata = PngInfo()
        for key, value in metadata.items():
            png_metadata.add_text(key, value)
        pil_image.save(path, pnginfo=png_metadata)
        click.echo(f"\nImage saved to: {path} ({pil_image.width}x{pil_image.height})")

    return pil_image.size


@click.group()
@click.version_option()
def main():
    """Nano Banana CLI - Explore Google's Nano Banana family of Gemini image models."""
    pass


@main.command()
@click.argument('prompt')
@click.option('--image', '-i', type=click.Path(exists=True), help='Input image for editing/composition')
@click.option('--reference', '-r', multiple=True, type=click.Path(exists=True), help='Reference images for consistency (can be used multiple times)')
@click.option('--output', '-o', default=None, help='Output filename (default: auto-generated with timestamp in output/)')
@click.option('--model', '-m', type=click.Choice([*MODELS, *MODEL_ALIASES], case_sensitive=False), default=DEFAULT_MODEL, show_default=True, help='Model: nb3 (Nano Banana 3), nb2.1, lite (fastest/cheapest), pro, nb2 (deprecated) or nb1 (deprecated). Older names still work: 3 = pro, 3.1 = nb2, 2 = nb1')
@click.option('--resolution', type=click.Choice(['0.5K', '1K', '2K', '4K', '8K'], case_sensitive=False), default='1K', show_default=True, help='Output resolution. lite and nb1: 1K only; 0.5K: nb2 only; 8K: nb3 only')
@click.option('--aspect-ratio', '-a', type=click.Choice(ALL_RATIOS), default=None, help='Shape of the image, such as 16:9 (default: the model decides)')
@click.option('--thinking', '-t', type=click.Choice(['minimal', 'medium', 'high'], case_sensitive=False), default=None, help="How much the model plans first; more costs more (default: the model's own, medium for nb3)")
@click.option('--transparent', is_flag=True, help='Transparent background (nb3 with PNG output only)')
@click.option('--quality', '-q', type=int, default=85, help='JPEG quality (1-100, default: 85, only applies to JPEG output)')
def generate(prompt, image, reference, output, model, resolution, aspect_ratio, thinking, transparent, quality):
    """Generate or edit an image based on a text prompt.

    \b
    Examples:
        nano-banana generate "a raccoon holding a sign that says I love trash"
        nano-banana generate "add a strawberry to the left eye" -i input.png -o output.png
        nano-banana generate "blog header image" --aspect-ratio 16:9 --resolution 2K -o ~/Projects/blog/header.jpg
        nano-banana generate "a banana logo" --transparent -o logo.png
        nano-banana generate "decompose the layers in this image" -i poster.png -o layer.png
        nano-banana generate "person in different scene" -r reference1.jpg -r reference2.jpg
        nano-banana generate "quick thumbnail concept" --model lite
    """
    if model == '3':
        click.echo("Note: --model 3 is Nano Banana Pro. For Nano Banana 3, use --model nb3.")
    model = MODEL_ALIASES.get(model, model)
    spec = MODELS[model]

    config = build_config(model, resolution, aspect_ratio, thinking, transparent)
    if transparent and output and Path(output).suffix.lower() != '.png':
        raise click.UsageError("--transparent needs a .png output file.")

    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise click.ClickException("GEMINI_API_KEY not found in environment variables. Please set it in your .env file.")

    output = resolve_output_path(output, model, resolution)

    click.echo(f"Using {spec.label} ({spec.id}, resolution: {resolution})")
    if spec.warning:
        click.echo(f"Warning: {spec.warning}", err=True)

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS, api_version=spec.api_version),
        )

        # Prompt first, then reference images, then the image to edit
        contents = [prompt]
        for ref_path in reference:
            click.echo(f"Loading reference image: {ref_path}")
            contents.append(Image.open(ref_path))
        if image:
            click.echo(f"Loading input image: {image}")
            contents.append(Image.open(image))

        click.echo(f"Generating image with prompt: {prompt}")
        response = client.models.generate_content(model=spec.id, contents=contents, config=config)

        # A reply can hold several images, for example when splitting layers
        images = []
        for part in response.parts or []:
            if part.thought:
                continue
            if part.text:
                click.echo(f"\nResponse: {part.text}")
            elif part.inline_data and part.inline_data.data:
                images.append(part.inline_data.data)

        metadata = {
            "prompt": prompt,
            "model": spec.id,
            "resolution": resolution,
            "timestamp": datetime.now().isoformat(),
        }
        if image:
            metadata["input_image"] = str(image)
        if reference:
            metadata["reference_images"] = ", ".join(str(r) for r in reference)

        paths = [output]
        if len(images) > 1:
            paths = [output.with_stem(f"{output.stem}_{n}") for n in range(1, len(images) + 1)]
        sizes = [save_image(data, path, metadata, quality) for data, path in zip(images, paths)]

        # Display usage and cost, which can apply even if no image came back
        cost_info = None
        if response.usage_metadata:
            cost_info = calculate_cost(spec, response.usage_metadata)
            click.echo("\n--- Usage & Cost ---")
            click.echo(f"Model: {spec.id}")
            click.echo(f"Input: {cost_info['input_tokens']:,} tokens, ${cost_info['input_cost']:.6f}")
            click.echo(f"Images: {len(images)} ({cost_info['image_tokens']:,} tokens), ${cost_info['image_cost']:.6f}")
            click.echo(f"Text and thinking: {cost_info['text_tokens'] + cost_info['thinking_tokens']:,} tokens, ${cost_info['text_and_thinking_cost']:.6f}")
            click.echo(f"Total cost: ${cost_info['total_cost']:.6f}")
            click.echo("-------------------")

        if not images:
            reason = response.candidates[0].finish_reason if response.candidates else None
            detail = f" (reason: {reason.name})" if reason else ""
            raise click.ClickException(f"No image was returned{detail}.")

        log_generation(prompt, paths[0], spec.id, resolution, image, reference, cost_info, extra={
            "output_files": [str(p) for p in paths],
            "image_sizes": [f"{w}x{h}" for w, h in sizes],
            "aspect_ratio": aspect_ratio,
            "thinking": thinking,
            "transparent": transparent,
        })

    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(str(e))


@main.command()
def info():
    """Display information about nano-banana capabilities."""
    info_text = """
Nano Banana Models (prices are per image, before input and thinking tokens):

═══════════════════════════════════════════════════════════════════════════
NB3 (default): Nano Banana 3 (gemini-nano-banana-3), released Dec 2026
═══════════════════════════════════════════════════════════════════════════
   - Generation and editing with clear, accurate text
   - Transparent backgrounds: --transparent
   - Layer splitting: ask it to "decompose the layers" of an input image;
     each layer is saved as its own file
   - Up to 14 reference images
   - Thinking: minimal, medium (default), high

💰 $0.0336 (1K), $0.0504 (2K), $0.113 (4K), $0.3402 (8K)
   Input $1.50, text and thinking $7.50 per 1M tokens

═══════════════════════════════════════════════════════════════════════════
NB2.1: Nano Banana 2.1 (gemini-nano-banana-2.1), released Oct 2026
═══════════════════════════════════════════════════════════════════════════
   - Same prices as nb3 up to 4K, without transparency, layers or 8K
   - Thinking: minimal, medium (default), high

💰 $0.0336 (1K), $0.0504 (2K), $0.113 (4K)
   Input $1.50, text and thinking $7.50 per 1M tokens

═══════════════════════════════════════════════════════════════════════════
LITE: Nano Banana 2 Lite (gemini-3.1-flash-lite-image), released Jun 2026
═══════════════════════════════════════════════════════════════════════════
   - Fastest and cheapest, for quick drafts and high volume; 1K only
   - Text and layout are less reliable than nb3
   - Thinking: minimal (default), high

💰 $0.0336 (1K)
   Input $0.25, text and thinking $1.50 per 1M tokens

═══════════════════════════════════════════════════════════════════════════
PRO: Nano Banana Pro (gemini-3-pro-image); also --model 3
═══════════════════════════════════════════════════════════════════════════
   - Text rendering, diagrams and multi-character consistency
   - Several times the price of nb3

💰 $0.134 (1K/2K), $0.24 (4K)
   Input $2.00, text and thinking $12.00 per 1M tokens

═══════════════════════════════════════════════════════════════════════════
NB2: Nano Banana 2 (gemini-3.1-flash-image); also --model 3.1
═══════════════════════════════════════════════════════════════════════════
   - Deprecated by Google, no shutdown date yet; use nb3 instead
   - Thinking: minimal (default), high

💰 $0.045 (0.5K), $0.067 (1K), $0.101 (2K), $0.151 (4K)
   Input $0.50, text and thinking $3.00 per 1M tokens

═══════════════════════════════════════════════════════════════════════════
NB1: the original Nano Banana (gemini-2.5-flash-image); also --model 2
═══════════════════════════════════════════════════════════════════════════
   - Deprecated: Google may shut it down from March 15, 2027
   - Around 1K only, with no thinking setting

💰 $0.039
   Input $0.30, text $2.50 per 1M tokens

═══════════════════════════════════════════════════════════════════════════
💡 TIPS FOR BEST RESULTS:
═══════════════════════════════════════════════════════════════════════════
   - Be detailed and specific in prompts
   - Avoid buzzwords (hyper-realistic, stunning, etc.)
   - Default style is photorealistic unless specified
   - Use reference images for character consistency
   - Write out the exact text you want in charts and diagrams
   - Try --thinking minimal to save about a cent on simple images

🔐 All images include an imperceptible SynthID watermark.
"""
    click.echo(info_text)


if __name__ == '__main__':
    main()
