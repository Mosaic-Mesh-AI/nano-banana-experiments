# Nano Banana Experiments

Exploring Google's Nano Banana family of Gemini image generation and editing models, from the fastest and cheapest (Nano Banana 2 Lite) to the newest (Nano Banana 3).

## Features

- Generate images from text prompts
- Edit existing images with natural language instructions
- Character consistency across multiple generations
- Image composition and merging
- Transparent backgrounds and layer splitting (Nano Banana 3)
- Multimodal reasoning capabilities

## Setup

Requires Python 3.11 or later.

1. Clone the repository
2. Copy `.env.example` to `.env` and add your Gemini API key
3. Create and activate virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install -e .
```

**Note:** You'll need to activate the virtual environment (`source venv/bin/activate`) each time you open a new terminal session.

## Usage

### Generate an image from text:

```bash
nano-banana generate "a raccoon holding a sign that says I love trash"
```

This uses the default model, Nano Banana 3 (`--model nb3`), at 1K.

### Choose the size and shape:

```bash
nano-banana generate "create a menu for a coffee shop" --resolution 2K --aspect-ratio 3:4
```

If the model doesn't support a setting, the command stops with an error before calling the API.

### Spend less on simple images:

```bash
nano-banana generate "a cozy reading nook illustration" --thinking minimal
nano-banana generate "quick thumbnail concept" --model lite
```

### Get a transparent background (Nano Banana 3, PNG only):

```bash
nano-banana generate "a simple banana logo" --transparent -o logo.png
```

### Edit an existing image:

```bash
nano-banana generate "add a strawberry to the left eye" -i input.png -o output.png
```

### Split an image into layers (Nano Banana 3):

```bash
nano-banana generate "decompose the layers in this image" -i poster.png -o layer.png
```

When the model returns several images, they're saved as `layer_1.png`, `layer_2.png` and so on. Each one adds to the cost.

### Use reference images for character consistency:

```bash
nano-banana generate "person in different scene" -r reference1.jpg -r reference2.jpg
```

### Generate JPEG output with custom path:

```bash
nano-banana generate "blog header image" --output ~/Projects/blog/assets/header.jpg --aspect-ratio 16:9 --resolution 2K
```

### Control JPEG quality (1-100, default: 85):

```bash
nano-banana generate "optimized web image" --output image.jpg --quality 90
```

### Get detailed information about model capabilities:

```bash
nano-banana info
```

This displays comprehensive information about all available models including:
- Image generation and editing capabilities
- Resolution options
- Pricing details
- Tips for best results

## Output Organization

### Auto-generated Filenames

When no `--output` is specified, images are automatically organized in date-based subdirectories:

```
output/
├── 2024-11-23/
│   ├── generated_lite_1K_20241123_143052.png
│   └── generated_nb3_2K_20241123_145321.png
├── 2024-11-24/
│   └── generated_nb3_4K_20241124_092145.png
└── generation_log.json
```

### Custom Output Paths

When using `--output`, you can specify:
- **Absolute paths**: `--output ~/Projects/blog/assets/image.jpg` (saves directly to specified location)
- **Relative paths**: `--output my-image.png` (saves to date-based subdirectory)
- **JPEG format**: Automatically converts to JPEG when path ends with `.jpg` or `.jpeg`
- **PNG format**: Saves as PNG when path ends with `.png` or for auto-generated names

The tool automatically:
- Expands `~` to your home directory
- Creates parent directories if they don't exist
- Converts RGBA to RGB for JPEG compatibility

**Note:** JPEG conversion happens locally on your machine after the API call, so there's no additional cost for JPEG output. The API pricing is the same whether you save as PNG or JPEG.

### Generation Logging

All generations are tracked in `output/generation_log.json` with:
- Timestamp
- Prompt text
- Output file paths and actual pixel sizes
- Model, resolution, aspect ratio and thinking level requested
- Input/reference images (if any)
- Token counts and cost breakdown (input, image, text and thinking, total)

Costs are calculated from the token counts the API returns and the list prices in `nano_banana/cli.py`. Entries logged before December 2026 used a flat price per image and left out thinking.

### Image Metadata

Generated images include embedded metadata:

**PNG files** (in PNG info fields):
- Original prompt
- Model name and version
- Resolution setting
- Generation timestamp
- Input/reference image paths (if used)

**JPEG files** (in JPEG comment field as JSON):
- Same metadata as PNG, stored in JSON format
- Optimized for web with configurable quality setting

You can view PNG metadata using image viewers or tools that read PNG metadata. JPEG metadata can be extracted using tools like `exiftool` or by reading the JPEG comment field.

## API Key

Create an API key in [Google AI Studio](https://aistudio.google.com/). The image models have no free API tier, so the key's project needs billing turned on.

## Model Details

Prices are per image as of December 2026, before input and thinking tokens. See [Google's pricing page](https://aistudio.google.com/docs/pricing) for current prices.

| `--model` | Model | 0.5K | 1K | 2K | 4K | 8K |
|---|---|---|---|---|---|---|
| `nb3` (default) | Nano Banana 3, `gemini-nano-banana-3` | - | $0.0336 | $0.0504 | $0.113 | $0.3402 |
| `nb2.1` | Nano Banana 2.1, `gemini-nano-banana-2.1` | - | $0.0336 | $0.0504 | $0.113 | - |
| `lite` | Nano Banana 2 Lite, `gemini-3.1-flash-lite-image` | - | $0.0336 | - | - | - |
| `pro` | Nano Banana Pro, `gemini-3-pro-image` | - | $0.134 | $0.134 | $0.24 | - |
| `nb2` (deprecated) | Nano Banana 2, `gemini-3.1-flash-image` | $0.045 | $0.067 | $0.101 | $0.151 | - |
| `nb1` (deprecated) | Nano Banana, `gemini-2.5-flash-image` | - | $0.039 | - | - | - |

- **Older names still work:** `--model 3` is `pro` (not Nano Banana 3), `3.1` is `nb2` and `2` is `nb1`.
- **Deprecated models:** Google may shut down `nb1` from March 15, 2027. `nb2` has no shutdown date yet.
- **Thinking:** `nb3` and `nb2.1` accept `minimal`, `medium` (default) and `high`. `lite` and `nb2` accept `minimal` (default) and `high`. It can't be set for `pro` or `nb1`.
- **Watermark:** all images include an imperceptible SynthID watermark.

### What images really cost

Measured in December 2026 with three blog-style prompts at 1K (one prompt for Pro), from token counts and list prices:

| Model | Average total per image | Average time |
|---|---|---|
| `lite` | $0.034 | 3 sec |
| `nb3 --thinking minimal` | $0.038 | 6 sec |
| `nb3` | $0.046 | 10 sec |
| `pro` | $0.144 | 12 sec |

## Resources

- [Google AI Studio](https://aistudio.google.com/)
- [Gemini API Documentation](https://aistudio.google.com/docs)
