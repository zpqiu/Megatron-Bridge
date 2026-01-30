#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Test example for direct export of blockwise FP8 weights and scaling factors.

This script demonstrates the new FP8 export functionality that avoids unnecessary
de-quantization to BF16 during export. It directly exports:
  - FP8 weights (as Float8BlockwiseQTensor)
  - Corresponding scale_inv tensors

Environment Variables:
    HF_MODEL_PATH: Path to the HuggingFace model (required)
    OUTPUT_DIR: Directory to save the exported weights (default: ./fp8_export)

Usage:
    # Single GPU test (no torchrun needed)
    HF_MODEL_PATH=/path/to/hf_model python examples/conversion/export_fp8_weights.py
"""

import argparse
import os
import sys

import torch
from rich.console import Console
from rich.table import Table

from megatron.bridge import AutoBridge


console = Console()


def print_weight_info(name: str, weight: torch.Tensor, has_scale_inv: bool = False) -> dict:
    """Extract and return weight information for display."""
    info = {
        "name": name,
        "shape": str(tuple(weight.shape)),
        "dtype": str(weight.dtype),
        "device": str(weight.device),
    }

    # Check if this is a scale_inv tensor
    if "_scale_inv" in name:
        info["type"] = "scale_inv"
        info["min"] = f"{weight.min().item():.6f}"
        info["max"] = f"{weight.max().item():.6f}"
    else:
        # FP8 weights are stored as uint8 with separate scale_inv tensors
        # torch.float8_e4m3fn and torch.float8_e5m2 also show as uint8 in safetensors
        if weight.dtype == torch.uint8 and has_scale_inv:
            info["type"] = "FP8 (e4m3)"
        elif weight.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            info["type"] = "FP8"
        else:
            info["type"] = "weight"
        info["numel"] = str(weight.numel())

    return info


def main(
    hf_model_path: str,
    output_dir: str = "./fp8_export",
    max_weights_to_show: int = 20,
    save_weights: bool = False,
) -> None:
    """Test direct FP8 weight export functionality."""

    console.print("[bold blue]FP8 Weight Export Test[/bold blue]")
    console.print(f"HF Model Path: {hf_model_path}")
    console.print(f"Output Directory: {output_dir}")
    console.print()

    # Initialize bridge from HF model
    bridge = AutoBridge.from_hf_pretrained(hf_model_path)

    # Set export_weight_dtype to fp8 to enable direct FP8 export
    bridge.export_weight_dtype = "fp8"

    console.print("[green]Bridge initialized with export_weight_dtype='fp8'[/green]")

    # Get model provider and configure for FP8
    model_provider = bridge.to_megatron_provider(load_weights=True)

    # Enable FP8 param gather for blockwise FP8 weights
    model_provider.fp8 = "e4m3"
    model_provider.fp8_param = True
    model_provider.fp8_recipe = "blockwise"

    # Finalize and create model using the configured provider directly
    model_provider.finalize()

    console.print("[green]Model provider configured with FP8 params enabled[/green]")

    # Convert HF model to Megatron format with FP8 weights
    console.print("[yellow]Converting HF model to Megatron format with FP8...[/yellow]")
    megatron_model = model_provider.provide_distributed_model(wrap_with_ddp=False)

    console.print("[green]Model loaded successfully[/green]")
    console.print()

    # Export weights using the new FP8 export path
    console.print("[bold]Exporting FP8 weights...[/bold]")
    console.print()

    # First pass: collect all weights and identify scale_inv tensors
    all_weights = []
    scale_inv_names = set()

    for name, weight in bridge.export_hf_weights(megatron_model, cpu=True, show_progress=True):
        all_weights.append((name, weight))
        if "_scale_inv" in name:
            # Extract the base weight name that this scale_inv corresponds to
            base_name = name.replace("_scale_inv", "")
            scale_inv_names.add(base_name)

    # Second pass: categorize and count
    weight_infos = []
    fp8_weight_count = 0
    scale_inv_count = 0
    uint8_with_scale_count = 0

    for name, weight in all_weights:
        has_scale_inv = name in scale_inv_names
        info = print_weight_info(name, weight, has_scale_inv)
        weight_infos.append(info)

        if "_scale_inv" in name:
            scale_inv_count += 1
        elif weight.dtype == torch.uint8 and has_scale_inv:
            uint8_with_scale_count += 1
        elif weight.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            fp8_weight_count += 1

    total_count = len(all_weights)

    # Display results
    console.print()
    console.print("[bold green]Export Summary:[/bold green]")
    console.print(f"  Total weights exported: {total_count}")
    console.print(f"  FP8 weights (uint8 + scale_inv): {uint8_with_scale_count}")
    console.print(f"  Scale_inv tensors: {scale_inv_count}")
    if fp8_weight_count > 0:
        console.print(f"  Native FP8 dtype weights: {fp8_weight_count}")
    console.print()

    # Create table for weight details
    table = Table(title=f"Exported Weights (showing first {max_weights_to_show})")
    table.add_column("Name", style="cyan", no_wrap=False)
    table.add_column("Shape", style="magenta")
    table.add_column("Dtype", style="green")
    table.add_column("Type", style="yellow")

    for info in weight_infos[:max_weights_to_show]:
        table.add_row(
            info["name"],
            info["shape"],
            info["dtype"],
            info["type"],
        )

    if len(weight_infos) > max_weights_to_show:
        table.add_row("...", "...", "...", "...")
        table.add_row(
            f"(+{len(weight_infos) - max_weights_to_show} more)",
            "",
            "",
            "",
        )

    console.print(table)

    # Optionally save the exported weights
    if save_weights:
        console.print()
        console.print(f"[yellow]Saving weights to {output_dir}...[/yellow]")

        bridge.save_hf_pretrained(megatron_model, output_dir)

        console.print(f"[green]Weights saved to {output_dir}[/green]")

    console.print()
    console.print("[bold green]FP8 export test completed![/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test direct FP8 weight export functionality"
    )
    parser.add_argument(
        "--hf-model-path",
        type=str,
        default=os.environ.get("HF_MODEL_PATH"),
        help="Path to the HuggingFace model (or set HF_MODEL_PATH env var)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.environ.get("OUTPUT_DIR", "./fp8_export"),
        help="Directory to save exported weights",
    )
    parser.add_argument(
        "--max-weights-to-show",
        type=int,
        default=20,
        help="Maximum number of weights to display in the table",
    )
    parser.add_argument(
        "--save-weights",
        action="store_true",
        help="Save the exported weights to output directory",
    )

    args = parser.parse_args()

    if not args.hf_model_path:
        console.print("[red]Error: HF_MODEL_PATH environment variable or --hf-model-path argument is required[/red]")
        console.print("Usage: HF_MODEL_PATH=/path/to/model python examples/conversion/export_fp8_weights.py")
        sys.exit(1)

    main(
        hf_model_path=args.hf_model_path,
        output_dir=args.output_dir,
        max_weights_to_show=args.max_weights_to_show,
        save_weights=args.save_weights,
    )

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
