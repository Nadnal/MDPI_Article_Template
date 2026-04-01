"""Example usage and demo of the Grasping Assistant system."""

import sys
import argparse
import cv2
from main_pipeline import GraspingAssistant


def demo_camera(enable_gpu: bool = True):
    """Run real-time camera demonstration."""
    print("=" * 60)
    print("Interactive Vision-Assisted Object Grasping System")
    print("Real-time Camera Demo")
    print("=" * 60)

    # Initialize system
    try:
        assistant = GraspingAssistant(config_path='config.yaml', enable_gpu=enable_gpu)
    except Exception as e:
        print(f"Error initializing system: {e}")
        return

    # Get target object
    print("\nAvailable objects:")
    print("- bottle, cup, phone, earbuds, powerbank, keyboard, mouse, book, apple, scissors, fork, spoon")

    target = input("\nEnter target object name: ").strip().lower()

    if not assistant.set_target_object(target):
        print(f"Invalid target object: {target}")
        return

    print(f"\nLooking for: {target}")
    print("Press 'q' to quit, 'r' to reset guidance")
    print("\nStarting camera stream...")

    # Run camera stream
    assistant.run_camera_stream(camera_id=0, visualize=True)

    # Print statistics
    stats = assistant.get_performance_stats()
    print("\n" + "=" * 60)
    print("Performance Statistics")
    print("=" * 60)
    print(f"Average FPS: {stats['avg_fps']:.1f}")
    print(f"Average Latency: {stats['avg_latency_ms']:.1f} ms")
    print(f"Average Detection Time: {stats['avg_detection_ms']:.1f} ms")
    print(f"Average Tracking Time: {stats['avg_tracking_ms']:.1f} ms")


def demo_video(video_path, enable_gpu: bool = True):
    """Process video file."""
    print("=" * 60)
    print("Interactive Vision-Assisted Object Grasping System")
    print("Video Processing Demo")
    print("=" * 60)

    # Initialize system
    try:
        assistant = GraspingAssistant(config_path='config.yaml', enable_gpu=enable_gpu)
    except Exception as e:
        print(f"Error initializing system: {e}")
        return

    # Get target object
    print("\nAvailable objects:")
    print("- bottle, cup, phone, earbuds, powerbank, keyboard, mouse, book, apple, scissors, fork, spoon")

    target = input("\nEnter target object name: ").strip().lower()

    if not assistant.set_target_object(target):
        print(f"Invalid target object: {target}")
        return

    print(f"\nProcessing video: {video_path}")
    print(f"Target object: {target}")

    # Process video
    stats = assistant.process_video(video_path, target, visualize=True)

    # Print statistics
    print("\n" + "=" * 60)
    print("Video Processing Results")
    print("=" * 60)
    print(f"Total Frames: {stats['total_frames']}")
    print(f"Success Frames: {stats['success_frames']}")
    print(f"Success Rate: {stats['success_rate']:.2%}")
    print(f"Average Latency: {stats['avg_latency_ms']:.1f} ms")
    print(f"Average FPS: {stats['avg_fps']:.1f}")


def demo_image(image_path, enable_gpu: bool = True):
    """Process single image."""
    print("=" * 60)
    print("Interactive Vision-Assisted Object Grasping System")
    print("Image Processing Demo")
    print("=" * 60)

    # Initialize system
    try:
        assistant = GraspingAssistant(config_path='config.yaml', enable_gpu=enable_gpu)
    except Exception as e:
        print(f"Error initializing system: {e}")
        return

    # Get target object
    print("\nAvailable objects:")
    print("- bottle, cup, phone, earbuds, powerbank, keyboard, mouse, book, apple, scissors, fork, spoon")

    target = input("\nEnter target object name: ").strip().lower()

    if not assistant.set_target_object(target):
        print(f"Invalid target object: {target}")
        return

    # Load and process image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error loading image: {image_path}")
        return

    print(f"\nProcessing image: {image_path}")
    print(f"Target object: {target}")

    # Process frame
    results = assistant.process_frame(frame)

    # Visualize results
    frame_viz = assistant.visualize_results(frame, results)

    # Display and save
    cv2.imshow("Image Processing Results", frame_viz)
    cv2.imwrite("output_image.jpg", frame_viz)
    print("\nResults saved to 'output_image.jpg'")

    # Print results
    if results['detection']:
        det = results['detection']
        print(f"\nDetection found:")
        print(f"  Class: {det['class']}")
        print(f"  Confidence: {det['confidence']:.2%}")

    if results['spatial_analysis']:
        analysis = results['spatial_analysis']
        print(f"\nSpatial Analysis:")
        print(f"  Distance: {analysis['distance_2d']:.3f}")
        print(f"  Direction: {analysis['direction']}")
        print(f"  In Reach: {analysis['is_near']}")
        print(f"  Alignment: H={analysis['alignment']['horizontal']:.2f}, V={analysis['alignment']['vertical']:.2f}")

    if results['guidance']:
        print(f"\nGuidance: {results['guidance']}")

    print(f"\nLatency: {results['latency_ms']:.1f} ms")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(
        description='Interactive Vision-Assisted Object Grasping System Demo'
    )
    parser.add_argument(
        'mode',
        choices=['camera', 'video', 'image'],
        help='Demo mode'
    )
    parser.add_argument(
        'path',
        nargs='?',
        help='Path to video or image file (required for video/image modes)'
    )
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Disable GPU acceleration'
    )

    args = parser.parse_args()

    if args.mode == 'camera':
        demo_camera(enable_gpu=not args.no_gpu)
    elif args.mode == 'video':
        if not args.path:
            print("Error: path required for video mode")
            sys.exit(1)
        demo_video(args.path, enable_gpu=not args.no_gpu)
    elif args.mode == 'image':
        if not args.path:
            print("Error: path required for image mode")
            sys.exit(1)
        demo_image(args.path, enable_gpu=not args.no_gpu)


if __name__ == '__main__':
    main()
