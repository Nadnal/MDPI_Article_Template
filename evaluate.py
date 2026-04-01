"""Evaluation script for the grasping assistance system."""

import os
import cv2
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List
from datetime import datetime

from main_pipeline import GraspingAssistant


class Evaluator:
    """Evaluation framework for grasping assistance system."""

    def __init__(self, config_path: str = 'config.yaml', test_data_dir: str = 'test_data'):
        """Initialize evaluator.

        Args:
            config_path: Path to configuration file
            test_data_dir: Directory containing test videos/images
        """
        self.config_path = config_path
        self.test_data_dir = test_data_dir
        self.logger = logging.getLogger('Evaluator')

        # Create test data directory if it doesn't exist
        Path(test_data_dir).mkdir(parents=True, exist_ok=True)

        # Initialize system
        self.assistant = GraspingAssistant(config_path=config_path, enable_gpu=True)

    def evaluate_video(self, video_path: str, target_object: str, video_name: str = "") -> Dict:
        """Evaluate system on a video file.

        Args:
            video_path: Path to video file
            target_object: Target object to detect
            video_name: Name for reporting

        Returns:
            Dictionary with evaluation metrics
        """
        self.logger.info(f"Evaluating video: {video_path}")

        video_name = video_name or Path(video_path).stem
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            self.logger.error(f"Cannot open video: {video_path}")
            return {}

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Set target
        if not self.assistant.set_target_object(target_object):
            self.logger.error(f"Invalid target object: {target_object}")
            return {}

        # Metrics
        frame_count = 0
        success_count = 0
        total_latency = 0
        detection_latencies = []
        tracking_latencies = []
        distances_to_object = []
        directions = []
        alignment_scores = []

        # Process frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.assistant.process_frame(frame)
            frame_count += 1

            if results['success']:
                success_count += 1

            total_latency += results['latency_ms']

            # Collect detailed metrics
            if results['spatial_analysis']:
                analysis = results['spatial_analysis']
                distances_to_object.append(analysis['distance_2d'])
                directions.append(analysis['direction'])
                alignment_scores.append(analysis['alignment']['overall'])

            # Progress
            if frame_count % 100 == 0:
                self.logger.info(f"  Processed {frame_count}/{total_frames} frames")

        cap.release()

        # Calculate metrics
        metrics = {
            'video_name': video_name,
            'target_object': target_object,
            'total_frames': frame_count,
            'success_frames': success_count,
            'success_rate': success_count / frame_count if frame_count > 0 else 0,
            'avg_latency_ms': total_latency / frame_count if frame_count > 0 else 0,
            'video_fps': fps,
            'video_resolution': (width, height),
            'avg_distance': np.mean(distances_to_object) if distances_to_object else 0,
            'avg_alignment': np.mean(alignment_scores) if alignment_scores else 0,
            'min_distance': np.min(distances_to_object) if distances_to_object else 0,
            'max_distance': np.max(distances_to_object) if distances_to_object else 0,
        }

        self.logger.info(f"Video evaluation complete: {metrics}")
        return metrics

    def evaluate_dataset(self, dataset_path: str = None, target_objects: List[str] = None) -> Dict:
        """Evaluate system on a dataset of videos.

        Args:
            dataset_path: Path to dataset directory or None to use test_data_dir
            target_objects: List of target objects to evaluate

        Returns:
            Dictionary with aggregated metrics
        """
        dataset_path = dataset_path or self.test_data_dir
        target_objects = target_objects or ['bottle', 'cup', 'phone']

        self.logger.info(f"Evaluating dataset: {dataset_path}")

        all_metrics = []

        # Find video files
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        video_files = [f for f in Path(dataset_path).rglob('*')
                      if f.suffix.lower() in video_extensions]

        if not video_files:
            self.logger.warning(f"No video files found in {dataset_path}")
            return {}

        self.logger.info(f"Found {len(video_files)} video files")

        # Evaluate each video
        for video_path in sorted(video_files):
            # Infer target from filename or use first target
            target = target_objects[0]
            for obj in target_objects:
                if obj.lower() in video_path.name.lower():
                    target = obj
                    break

            metrics = self.evaluate_video(str(video_path), target)
            if metrics:
                all_metrics.append(metrics)

        # Aggregate metrics
        if not all_metrics:
            return {}

        aggregated = {
            'total_videos': len(all_metrics),
            'videos': all_metrics,
            'overall_success_rate': np.mean([m['success_rate'] for m in all_metrics]),
            'overall_avg_latency_ms': np.mean([m['avg_latency_ms'] for m in all_metrics]),
            'overall_avg_alignment': np.mean([m['avg_alignment'] for m in all_metrics]),
            'timestamp': datetime.now().isoformat(),
        }

        return aggregated

    def evaluate_accuracy(self, ground_truth_file: str) -> Dict:
        """Evaluate detection accuracy against ground truth.

        Args:
            ground_truth_file: JSON file with ground truth annotations

        Returns:
            Accuracy metrics (precision, recall, F1)
        """
        self.logger.info(f"Evaluating accuracy with ground truth: {ground_truth_file}")

        # Load ground truth
        with open(ground_truth_file, 'r') as f:
            ground_truth = json.load(f)

        tp, fp, fn = 0, 0, 0

        for image_path, annotations in ground_truth.items():
            if not os.path.exists(image_path):
                self.logger.warning(f"Image not found: {image_path}")
                continue

            frame = cv2.imread(image_path)
            results = self.assistant.process_frame(frame)

            # Compare with ground truth
            predicted = results['detection'] is not None
            has_object = len(annotations['objects']) > 0

            if predicted and has_object:
                tp += 1
            elif predicted and not has_object:
                fp += 1
            elif not predicted and has_object:
                fn += 1

        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        metrics = {
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
        }

        self.logger.info(f"Accuracy evaluation: {metrics}")
        return metrics

    def benchmark_latency(self, num_frames: int = 100, resolution: tuple = (640, 480)) -> Dict:
        """Benchmark system latency.

        Args:
            num_frames: Number of frames to process
            resolution: Frame resolution

        Returns:
            Latency statistics
        """
        self.logger.info(f"Benchmarking latency ({num_frames} frames, {resolution})")

        # Generate dummy frames
        latencies = []

        for i in range(num_frames):
            frame = np.random.randint(0, 255, (resolution[1], resolution[0], 3), dtype=np.uint8)
            results = self.assistant.process_frame(frame)
            latencies.append(results['latency_ms'])

            if (i + 1) % 20 == 0:
                self.logger.info(f"  Processed {i + 1}/{num_frames} frames")

        # Calculate statistics
        latencies = np.array(latencies)
        stats = {
            'num_frames': num_frames,
            'resolution': resolution,
            'min_latency_ms': float(np.min(latencies)),
            'max_latency_ms': float(np.max(latencies)),
            'mean_latency_ms': float(np.mean(latencies)),
            'median_latency_ms': float(np.median(latencies)),
            'std_latency_ms': float(np.std(latencies)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'fps': 1000.0 / np.mean(latencies),
        }

        self.logger.info(f"Latency statistics: {stats}")
        return stats

    def save_results(self, metrics: Dict, output_file: str = 'evaluation_results.json'):
        """Save evaluation results to file.

        Args:
            metrics: Metrics dictionary
            output_file: Output file path
        """
        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)

        self.logger.info(f"Results saved to {output_file}")

    def generate_report(self, metrics: Dict, output_file: str = 'evaluation_report.txt'):
        """Generate human-readable evaluation report.

        Args:
            metrics: Metrics dictionary
            output_file: Output file path
        """
        with open(output_file, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("GRASPING ASSISTANCE SYSTEM - EVALUATION REPORT\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Evaluation Timestamp: {metrics.get('timestamp', 'N/A')}\n\n")

            if 'videos' in metrics:
                f.write("DATASET EVALUATION\n")
                f.write("-" * 70 + "\n")
                f.write(f"Total Videos: {metrics['total_videos']}\n")
                f.write(f"Overall Success Rate: {metrics['overall_success_rate']:.2%}\n")
                f.write(f"Overall Avg Latency: {metrics['overall_avg_latency_ms']:.1f}ms\n")
                f.write(f"Overall Avg Alignment: {metrics['overall_avg_alignment']:.2f}\n\n")

                f.write("INDIVIDUAL VIDEO RESULTS\n")
                f.write("-" * 70 + "\n")
                for video_metrics in metrics['videos']:
                    f.write(f"\nVideo: {video_metrics['video_name']}\n")
                    f.write(f"  Target: {video_metrics['target_object']}\n")
                    f.write(f"  Success Rate: {video_metrics['success_rate']:.2%}\n")
                    f.write(f"  Avg Latency: {video_metrics['avg_latency_ms']:.1f}ms\n")
                    f.write(f"  Avg Alignment: {video_metrics['avg_alignment']:.2f}\n")

        self.logger.info(f"Report saved to {output_file}")


def main():
    """Run evaluation."""
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate grasping assistance system')
    parser.add_argument('--mode', choices=['dataset', 'latency', 'accuracy'],
                       default='dataset', help='Evaluation mode')
    parser.add_argument('--data-dir', default='test_data', help='Test data directory')
    parser.add_argument('--output', default='evaluation_results.json', help='Output file')

    args = parser.parse_args()

    evaluator = Evaluator(test_data_dir=args.data_dir)

    if args.mode == 'dataset':
        metrics = evaluator.evaluate_dataset()
    elif args.mode == 'latency':
        metrics = evaluator.benchmark_latency()
    elif args.mode == 'accuracy':
        metrics = evaluator.evaluate_accuracy('ground_truth.json')

    if metrics:
        evaluator.save_results(metrics, args.output)
        evaluator.generate_report(metrics, args.output.replace('.json', '.txt'))
        print(f"Evaluation complete. Results saved to {args.output}")
    else:
        print("Evaluation failed. No results.")


if __name__ == '__main__':
    main()
