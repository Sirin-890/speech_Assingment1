import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import os

# Assuming your provided script is saved as 'materializer.py'
from materializer import materialize_common_voice_subset

def run_audit(subset_name="audit_subset"):
    print("Materializing dataset for audit...")
    subset = materialize_common_voice_subset(
        split="test", 
        max_examples=1000, 
        subset_name=subset_name,
        balance_by_gender=False
    )
    
    df = pd.DataFrame(subset.rows)
    
    # --- 1. Documentation Debt ---
    debt = {
        "Missing Age": (df['age_bucket'] == "unknown").mean() * 100,
        "Missing Gender": (df['gender'] == "unknown").mean() * 100,
        "Missing Accent": (df['accent'] == "unknown").mean() * 100
    }
    
    # --- 2. Representation Bias ---
    gender_counts = df[df['gender'] != 'unknown']['gender'].value_counts(normalize=True) * 100
    age_counts = df[df['age_bucket'] != 'unknown']['age_bucket'].value_counts(normalize=True) * 100
    
    # --- 3. Plotting and Exporting ---
    print("Generating audit_plots.pdf...")
    with PdfPages('audit_plots.pdf') as pdf:
        # Plot 1: Documentation Debt
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(debt.keys(), debt.values(), color=['red', 'orange', 'yellow'])
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Documentation Debt: Missing Metadata')
        ax.set_ylim(0, 100)
        pdf.savefig(fig)
        plt.close()
        
        # Plot 2: Gender Representation
        fig, ax = plt.subplots(figsize=(8, 5))
        gender_counts.plot(kind='bar', ax=ax, color=['blue', 'pink'])
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Representation Bias: Gender Distribution (Known)')
        ax.set_ylim(0, 100)
        pdf.savefig(fig)
        plt.close()

        # Plot 3: Age Representation
        fig, ax = plt.subplots(figsize=(8, 5))
        age_counts.plot(kind='bar', ax=ax, color=['green', 'purple'])
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Representation Bias: Age Distribution (Known)')
        ax.set_ylim(0, 100)
        pdf.savefig(fig)
        plt.close()
        
    print("Audit complete. Results saved to audit_plots.pdf")

if __name__ == "__main__":
    run_audit()