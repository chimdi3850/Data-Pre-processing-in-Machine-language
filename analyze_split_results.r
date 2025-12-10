# analyze_split_results.py
import pandas as pd

print("Loading split experiment results...")
try:
    # Read the CSV file
    results = pd.read_csv('split_experiment_results.csv')
    
    print("\n=== Split Experiment Results ===")
    print(results)
    
    print("\n=== Summary ===")
    print(f"Number of experiments: {len(results)}")
    print(f"Best test accuracy: {results['test_accuracy'].max():.4f}")
    print(f"Average generalization gap: {results['generalization_gap'].mean():.4f}")
    
    # Save analysis summary
    summary = {
        'total_experiments': len(results),
        'best_train_ratio': results.loc[results['test_accuracy'].idxmax(), 'train_ratio'],
        'best_test_accuracy': results['test_accuracy'].max(),
        'avg_generalization_gap': results['generalization_gap'].mean()
    }
    
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv('experiment_summary.csv', index=False)
    print("\nSummary saved to 'experiment_summary.csv'")
    
except FileNotFoundError:
    print("Error: 'split_experiment_results.csv' not found.")
    print("Please make sure the file exists in the current directory.")
except Exception as e:
    print(f"Error: {e}")