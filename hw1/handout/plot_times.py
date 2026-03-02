#!/usr/bin/env python3
"""
Script to plot attention computation times from multiple experiment directories.

Usage:
    python plot_times.py dir1,dir2,dir3
    python plot_times.py chargpt_55_200_h1,chargpt_55_200_h2,chargpt_55_200_h3,chargpt_55_200_h6

The script will look for attention_computation_time.json files in each specified directory
and create a comparative time plot showing average attention computation time per iteration.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import sys
from pathlib import Path


def load_attention_times(directory_path):
    """
    Load attention computation times from an attention_computation_time.json file.
    
    Args:
        directory_path (str): Path to the directory containing attention_computation_time.json
        
    Returns:
        list: List of time values in milliseconds, or None if file not found/invalid
    """
    times_file = os.path.join(directory_path, 'attention_computation_time.json')
    
    if not os.path.exists(times_file):
        print(f"Warning: attention_computation_time.json not found in {directory_path}")
        return None
    
    try:
        with open(times_file, 'r') as f:
            times = json.load(f)
        
        if not isinstance(times, list):
            print(f"Warning: attention_computation_time.json in {directory_path} is not a list")
            return None
        
        # Return times in seconds (no conversion)
        return times
            
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error reading {times_file}: {e}")
        return None


def plot_attention_times(directories, base_path="out", save_path=None, title="Attention Computation Time Comparison", legend_labels=None):
    """
    Plot average attention computation times from multiple directories as a bar chart.
    
    Args:
        directories (list): List of directory names
        base_path (str): Base path where directories are located
        save_path (str): Path to save the plot (optional)
        title (str): Title for the plot
        legend_labels (list): Custom legend labels (optional)
    """
    plt.figure(figsize=(10, 6))
    
    # Use blue color for all bars
    colors = ['blue'] * len(directories)
    
    averages = []
    labels = []
    
    for i, directory in enumerate(directories):
        directory_path = os.path.join(base_path, directory)
        times = load_attention_times(directory_path)
        
        if times is not None:
            # Calculate average time per iteration
            avg_time = np.mean(times)
            averages.append(avg_time)
            
            # Use custom legend label if provided, otherwise use directory name
            label = legend_labels[i] if legend_labels and i < len(legend_labels) else directory
            labels.append(label)
        else:
            print(f"Skipping {directory} due to missing or invalid data")
    
    if averages:
        # Create bar chart
        x_pos = np.arange(len(labels))
        bars = plt.bar(x_pos, averages, color=colors[:len(averages)], alpha=0.8)
        
        # Add value labels on top of bars
        for bar, avg in zip(bars, averages):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(averages)*0.01,
                    f'{avg:.3f}ms', ha='center', va='bottom', fontsize=10)
        
        plt.xlabel('Number of Heads', fontsize=12)
        plt.ylabel('Average Attention Computation Time (ms)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xticks(x_pos, labels)
        plt.ylim(0, 3)  # Extend y-axis to 3 seconds
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    else:
        print("No valid data found to plot")


def main():
    parser = argparse.ArgumentParser(
        description='Plot attention computation times from multiple experiment directories',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python plot_times.py chargpt_55_200_h1,chargpt_55_200_h2,chargpt_55_200_h3,chargpt_55_200_h6
  python plot_times.py chargpt_55_200_h1,chargpt_55_200_h2 --base-path results --save-path times_plot.png
  python plot_times.py chargpt_55_200_h1,chargpt_55_200_h2,chargpt_55_200_h3,chargpt_55_200_h6 --legend-labels "1 head,2 heads,3 heads,6 heads" --title "Attention Time vs Number of Heads"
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
                       default='Attention Computation Time Comparison',
                       help='Title for the plot (default: Attention Computation Time Comparison)')
    parser.add_argument('--legend-labels', 
                       help='Comma-separated list of custom legend labels (optional)')
    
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
    
    if not directories:
        print("Error: No directories specified")
        sys.exit(1)
    
    # Check if base path exists
    if not os.path.exists(args.base_path):
        print(f"Error: Base path '{args.base_path}' does not exist")
        sys.exit(1)
    
    print(f"Plotting attention times for directories: {directories}")
    print(f"Base path: {args.base_path}")
    
    plot_attention_times(directories, args.base_path, args.save_path, args.title, legend_labels)


if __name__ == "__main__":
    main()
