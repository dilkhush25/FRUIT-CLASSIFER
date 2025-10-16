#!/usr/bin/env python3
"""
Comprehensive test runner for all project components
"""

import subprocess
import sys
import os
import time

def run_command(command, description):
    """Run a command and return success status"""
    print(f"\n{'='*50}")
    print(f"🔄 {description}")
    print(f"{'='*50}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print(f"✅ {description} - SUCCESS")
            if result.stdout:
                print("Output:", result.stdout[-500:])  # Last 500 chars
            return True
        else:
            print(f"❌ {description} - FAILED")
            print("Error:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} - TIMEOUT")
        return False
    except Exception as e:
        print(f"💥 {description} - EXCEPTION: {str(e)}")
        return False

def main():
    print("🚀 Running Comprehensive Project Tests")
    print("=" * 60)
    
    tests = [
        ("python -c \"import tensorflow; print('TensorFlow version:', tensorflow.__version__)\"", 
         "Checking TensorFlow Installation"),
        
        ("python -c \"import numpy, matplotlib, sklearn, PIL; print('All ML dependencies OK')\"", 
         "Checking ML Dependencies"),
        
        ("python test_fruit_classifier.py", 
         "Running Unit Tests"),
        
        ("python -c \"from fruit_classifier import FruitClassifier; c=FruitClassifier(); print('Import OK')\"", 
         "Testing Fruit Classifier Import"),
        
        ("python -c \"import tkinter; print('GUI libraries OK')\"", 
         "Checking GUI Dependencies"),
    ]
    
    results = []
    
    for command, description in tests:
        success = run_command(command, description)
        results.append((description, success))
        time.sleep(1)  # Brief pause between tests
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for description, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {description}")
    
    print(f"\n🎯 Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Project is ready to use.")
        print("\n📋 Available commands:")
        print("  python main.py                    - Simple GUI demo")
        print("  python demo.py                    - Fruit classifier demo")
        print("  python fruit_classifier_gui.py    - Full GUI interface")
        print("  python test_fruit_classifier.py   - Run unit tests")
    else:
        print("⚠️  Some tests failed. Check the output above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())