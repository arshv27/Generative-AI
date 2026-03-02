#!/usr/bin/env python3
"""
Script to plot training losses from multiple experiment directories.

Usage:
    python plotting.py dir1,dir2,dir3
    python plotting.py chargpt_51,chargpt_rope_51,chargpt_vanilla_51

The script will look for train_losses.json files in each specified directory
and create a comparative loss plot.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import sys
from pathlib import Path


def load_losses(directory_path):
    """
    Load training losses from a train_losses.json file.
    
    Args:
        directory_path (str): Path to the directory containing train_losses.json
        
    Returns:
        list: List of loss values, or None if file not found/invalid
    """
    losses_file = os.path.join(directory_path, 'train_losses.json')
    
    if not os.path.exists(losses_file):
        print(f"Warning: train_losses.json not found in {directory_path}")
        return None
    
    try:
        with open(losses_file, 'r') as f:
            losses = json.load(f)
        
        if not isinstance(losses, list):
            print(f"Warning: train_losses.json in {directory_path} is not a list")
            return None
            
        return losses
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error reading {losses_file}: {e}")
        return None


def load_combined_losses(directory_path, second_directory_path=None):
    """
    Load and combine training losses from one or two directories.
    
    Args:
        directory_path (str): Path to the first directory containing train_losses.json
        second_directory_path (str): Path to the second directory containing train_losses.json (optional)
        
    Returns:
        list: Combined list of loss values, or None if files not found/invalid
    """
    # Load first set of losses
    first_losses = load_losses(directory_path)
    if first_losses is None:
        return None
    
    # If no second directory provided, return first losses
    if second_directory_path is None:
        return first_losses
    
    # Load second set of losses
    second_losses = load_losses(second_directory_path)
    if second_losses is None:
        print(f"Warning: Could not load second losses from {second_directory_path}, using only first set")
        return first_losses
    
    # Combine the losses
    combined_losses = first_losses + second_losses
    print(f"Combined losses: {len(first_losses)} from {directory_path} + {len(second_losses)} from {second_directory_path} = {len(combined_losses)} total")
    
    return combined_losses


def plot_losses(directories, base_path="out", save_path=None, title="Training Loss Comparison", legend_labels=None, second_directories=None):
    """
    Plot training losses from multiple directories.
    
    Args:
        directories (list): List of directory names
        base_path (str): Base path where directories are located
        save_path (str): Path to save the plot (optional)
        title (str): Title for the plot
        legend_labels (list): Custom legend labels (optional)
        second_directories (list): List of second directory names to append losses (optional)
    """
    plt.figure(figsize=(12, 8))
    
    # Use specific colors in order: red, blue, green, orange
    color_list = ['red', 'blue', 'green', 'orange']
    colors = [color_list[i % len(color_list)] for i in range(len(directories))]
    
    for i, directory in enumerate(directories):
        directory_path = os.path.join(base_path, directory)
        
        # Get corresponding second directory if provided
        second_directory_path = None
        if second_directories and i < len(second_directories):
            second_directory_path = os.path.join(base_path, second_directories[i])
        
        # Load combined losses
        losses = load_combined_losses(directory_path, second_directory_path)
        
        if losses is not None:
            iterations = range(1, len(losses) + 1)
            # Use custom legend label if provided, otherwise use directory name
            label = legend_labels[i] if legend_labels and i < len(legend_labels) else directory
            plt.plot(iterations, losses, 
                    label=label, 
                    color=colors[i], 
                    linewidth=2)
        else:
            print(f"Skipping {directory} due to missing or invalid data")
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Plot training losses from multiple experiment directories',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python plotting.py chargpt_51,chargpt_rope_51,chargpt_vanilla_51
  python plotting.py chargpt_51,chargpt_rope_51 --base-path results --save-path loss_plot.png
  python plotting.py chargpt_vanilla_h1_55,chargpt_vanilla_h2_55,chargpt_vanilla_h3_55 --title "Vanilla Attention Comparison"
  python plotting.py chargpt_51,chargpt_rope_51 --legend-labels "Standard,ROPE" --title "Attention Mechanism Comparison"
  python plotting.py dir1,dir2 --second-directories dir1_cont,dir2_cont --legend-labels "Exp1,Exp2" --title "Extended Training"
        """
    )
    
    parser.add_argument('directories', 
                       help='Comma-separated list of directory names')
    parser.add_argument('--base-path', 
                       default='out',
                       help='Base path where directories are located (default: out)')
    parser.add_argument('--save-path', 
                       help='Path to save the plot (optional)')
    parser.add_argument('--title', 
                       default='Training Loss Comparison',
                       help='Title for the plot (default: Training Loss Comparison)')
    parser.add_argument('--legend-labels', 
                       help='Comma-separated list of custom legend labels (optional)')
    parser.add_argument('--second-directories', 
                       help='Comma-separated list of second directory names to append losses (optional)')
    
    args = parser.parse_args()
    
    # Parse comma-separated directories
    directories = [d.strip() for d in args.directories.split(',')]
    
    # Parse comma-separated legend labels if provided
    legend_labels = None
    if args.legend_labels:
        legend_labels = [label.strip() for label in args.legend_labels.split(',')]
        if len(legend_labels) != len(directories):
            print(f"Warning: Number of legend labels ({len(legend_labels)}) doesn't match number of directories ({len(directories)})")
            print("Using directory names for missing legend labels")
    
    # Parse comma-separated second directories if provided
    second_directories = None
    if args.second_directories:
        second_directories = [d.strip() for d in args.second_directories.split(',')]
        if len(second_directories) != len(directories):
            print(f"Warning: Number of second directories ({len(second_directories)}) doesn't match number of first directories ({len(directories)})")
            print("Some directories will not have corresponding second directories")
    
    if not directories:
        print("Error: No directories specified")
        sys.exit(1)
    
    # Check if base path exists
    if not os.path.exists(args.base_path):
        print(f"Error: Base path '{args.base_path}' does not exist")
        sys.exit(1)
    
    print(f"Plotting losses for directories: {directories}")
    if second_directories:
        print(f"Second directories for appending: {second_directories}")
    print(f"Base path: {args.base_path}")
    
    plot_losses(directories, args.base_path, args.save_path, args.title, legend_labels, second_directories)


if __name__ == "__main__":
    main()
