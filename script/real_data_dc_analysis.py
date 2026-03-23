"""
real_data_dc_analysis.py
=========================
Analyze REAL microfinance adoption data from Harvard dataset using
diffusion centrality method.

This uses the actual MF participation files (MF1.csv, MF2.csv, etc.)
from the Matlab Replication folder.

Author: Analysis for Financial Product Diffusion Research
Date: 2024
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from load_credit_network import CreditNetworkLoader


class RealDataDCAnalyzer:
    """
    Analyzer for REAL microfinance data with diffusion centrality.
    """

    def __init__(self, output_dir=None):
        """
        Initialize the analyzer.

        Args:
            output_dir: Directory to save results
        """
        self.loader = CreditNetworkLoader()

        if output_dir is None:
            self.output_dir = Path(r"D:\finatech\output\credit_product")
        else:
            self.output_dir = Path(output_dir)

        self.mf_data_path = Path(r"D:\finatech\dataset_of_credit_product\小额信贷扩散数据（Harvard）\Matlab Replication\India Networks")

        print(f"Real Data DC Analyzer initialized")
        print(f"MF data path: {self.mf_data_path}")
        print(f"Output directory: {self.output_dir}")

    def load_mf_participation(self, village_id):
        """
        Load actual microfinance participation data for a village.

        Args:
            village_id: Village number

        Returns:
            numpy array: Binary array (0/1) indicating MF participation
        """
        mf_file = self.mf_data_path / f"MF{village_id}.csv"

        if not mf_file.exists():
            return None

        # Load CSV - single column of 0/1 values
        mf_data = pd.read_csv(mf_file, header=None)
        mf_array = mf_data[0].values

        return mf_array

    def load_diffusion_centrality(self, village_id, relationship_type='allVillageRelationships'):
        """
        Load diffusion centrality scores for a village.

        Args:
            village_id: Village number
            relationship_type: Type of relationship network

        Returns:
            pandas DataFrame: Diffusion centrality scores
        """
        filename = self.output_dir / f"village_{village_id}_dc_{relationship_type}.csv"

        if not filename.exists():
            return None

        dc_df = pd.read_csv(filename)
        return dc_df

    def analyze_single_village(self, village_id, relationship_type='allVillageRelationships'):
        """
        Analyze single village with real MF data.

        Args:
            village_id: Village number
            relationship_type: Type of relationship network

        Returns:
            pandas DataFrame: Combined data with DC and MF participation
        """
        # Load diffusion centrality
        dc_df = self.load_diffusion_centrality(village_id, relationship_type)
        if dc_df is None:
            return None

        # Load MF participation
        mf_array = self.load_mf_participation(village_id)
        if mf_array is None:
            return None

        # Match sizes
        if len(dc_df) != len(mf_array):
            # Trim to minimum size
            min_size = min(len(dc_df), len(mf_array))
            dc_df = dc_df.iloc[:min_size].copy()
            mf_array = mf_array[:min_size]

        # Combine
        dc_df['mf_participant'] = mf_array
        dc_df['village'] = village_id

        return dc_df

    def analyze_all_villages_real_data(self, relationship_type='allVillageRelationships'):
        """
        Analyze all villages with REAL microfinance data.

        Args:
            relationship_type: Type of relationship network

        Returns:
            tuple: (combined_df, statistics)
        """
        print(f"\n{'='*80}")
        print(f"REAL DATA ANALYSIS: {relationship_type}")
        print(f"{'='*80}\n")

        all_data = []
        success_count = 0
        fail_count = 0

        for village_id in self.loader.village_ids:
            try:
                village_data = self.analyze_single_village(village_id, relationship_type)

                if village_data is not None:
                    all_data.append(village_data)
                    success_count += 1
                else:
                    fail_count += 1

            except Exception as e:
                print(f"  Error processing village {village_id}: {e}")
                fail_count += 1

        if len(all_data) == 0:
            print("Error: No villages could be processed")
            return None, None

        # Combine all villages
        combined_df = pd.concat(all_data, ignore_index=True)

        print(f"Successfully processed: {success_count} villages")
        print(f"Failed: {fail_count} villages")
        print(f"Total households: {len(combined_df)}")
        print(f"MF participants: {combined_df['mf_participant'].sum()} ({combined_df['mf_participant'].mean()*100:.2f}%)")

        # Calculate quartiles
        thresholds = {
            'q1': np.percentile(combined_df['diffusion_centrality'], 25),
            'q2': np.percentile(combined_df['diffusion_centrality'], 50),
            'q3': np.percentile(combined_df['diffusion_centrality'], 75)
        }

        print(f"\nDiffusion Centrality Quartile Thresholds:")
        print(f"  Q1 (25%): {thresholds['q1']:.6f}")
        print(f"  Q2 (50%): {thresholds['q2']:.6f}")
        print(f"  Q3 (75%): {thresholds['q3']:.6f}")

        # Assign quartiles
        def assign_quartile(score):
            if score <= thresholds['q1']:
                return 1
            elif score <= thresholds['q2']:
                return 2
            elif score <= thresholds['q3']:
                return 3
            else:
                return 4

        combined_df['dc_quartile'] = combined_df['diffusion_centrality'].apply(assign_quartile)

        # Calculate adoption by quartile
        quartile_analysis = combined_df.groupby('dc_quartile').agg({
            'mf_participant': ['sum', 'count', 'mean']
        }).reset_index()

        quartile_analysis.columns = ['dc_quartile', 'n_adopted', 'n_total', 'adoption_rate']

        print(f"\nAdoption by Diffusion Centrality Quartile (REAL DATA):")
        print(quartile_analysis.to_string(index=False))

        # Calculate correlation
        correlation_pearson, p_value_pearson = stats.pearsonr(
            combined_df['diffusion_centrality'],
            combined_df['mf_participant']
        )
        correlation_spearman, p_value_spearman = stats.spearmanr(
            combined_df['diffusion_centrality'],
            combined_df['mf_participant']
        )

        print(f"\nCorrelation Analysis (REAL DATA):")
        print(f"  Pearson correlation: {correlation_pearson:.4f} (p={p_value_pearson:.4e})")
        print(f"  Spearman correlation: {correlation_spearman:.4f} (p={p_value_spearman:.4e})")

        if p_value_spearman < 0.05:
            print(f"  Result: Statistically significant (p < 0.05)")
            if correlation_spearman > 0:
                print(f"  Direction: POSITIVE - Higher DC predicts higher adoption")
            else:
                print(f"  Direction: NEGATIVE - Higher DC predicts lower adoption")
        else:
            print(f"  Result: Not statistically significant (p >= 0.05)")

        statistics = {
            'relationship_type': relationship_type,
            'n_households': len(combined_df),
            'n_villages': success_count,
            'n_adopted': combined_df['mf_participant'].sum(),
            'adoption_rate': combined_df['mf_participant'].mean(),
            'pearson_r': correlation_pearson,
            'pearson_p': p_value_pearson,
            'spearman_r': correlation_spearman,
            'spearman_p': p_value_spearman
        }

        # Save results
        quartile_file = self.output_dir / f"REAL_dc_adoption_quartiles_{relationship_type}.csv"
        quartile_analysis.to_csv(quartile_file, index=False)
        print(f"\nSaved quartile analysis to: {quartile_file}")

        detailed_file = self.output_dir / f"REAL_dc_adoption_detailed_{relationship_type}.csv"
        combined_df.to_csv(detailed_file, index=False)
        print(f"Saved detailed data to: {detailed_file}")

        return combined_df, statistics

    def compare_with_kcore_real_data(self, relationship_type='allVillageRelationships'):
        """
        Compare diffusion centrality with k-core using REAL data.

        Args:
            relationship_type: Type of relationship network

        Returns:
            pandas DataFrame: Comparison results
        """
        print(f"\n{'='*80}")
        print(f"COMPARING DC VS K-CORE WITH REAL DATA")
        print(f"{'='*80}\n")

        # Run DC analysis
        combined_df, dc_stats = self.analyze_all_villages_real_data(relationship_type)

        if dc_stats is None:
            return None

        # For k-core, we need to re-analyze with real data
        # Load k-core scores and match with real MF data
        all_kcore_data = []

        for village_id in self.loader.village_ids:
            try:
                # Load k-shell values
                kshell_file = self.output_dir / f"village_{village_id}_kshell_{relationship_type}.csv"
                if not kshell_file.exists():
                    continue

                kshell_df = pd.read_csv(kshell_file)

                # Load MF participation
                mf_array = self.load_mf_participation(village_id)
                if mf_array is None:
                    continue

                # Match sizes
                if len(kshell_df) != len(mf_array):
                    min_size = min(len(kshell_df), len(mf_array))
                    kshell_df = kshell_df.iloc[:min_size].copy()
                    mf_array = mf_array[:min_size]

                kshell_df['mf_participant'] = mf_array
                kshell_df['village'] = village_id
                all_kcore_data.append(kshell_df)

            except Exception as e:
                pass

        if len(all_kcore_data) > 0:
            kcore_combined = pd.concat(all_kcore_data, ignore_index=True)

            # Calculate k-core correlation
            kcore_corr_spearman, kcore_p = stats.spearmanr(
                kcore_combined['k_shell'],
                kcore_combined['mf_participant']
            )

            print(f"K-Shell Correlation (REAL DATA):")
            print(f"  Spearman: {kcore_corr_spearman:.4f} (p={kcore_p:.4e})")
        else:
            kcore_corr_spearman = np.nan
            print(f"K-Shell: Could not calculate (no data)")

        # Create comparison
        comparison = pd.DataFrame([
            {
                'method': 'K-Shell',
                'correlation': kcore_corr_spearman,
                'abs_correlation': abs(kcore_corr_spearman) if not np.isnan(kcore_corr_spearman) else 0,
                'p_value': kcore_p if len(all_kcore_data) > 0 else np.nan
            },
            {
                'method': 'Diffusion Centrality',
                'correlation': dc_stats['spearman_r'],
                'abs_correlation': abs(dc_stats['spearman_r']),
                'p_value': dc_stats['spearman_p']
            }
        ])

        print(f"\n{relationship_type} - Method Comparison (REAL DATA):")
        print(comparison.to_string(index=False))

        # Determine winner
        winner_idx = comparison['abs_correlation'].idxmax()
        winner = comparison.loc[winner_idx, 'method']

        improvement = (comparison.loc[comparison['method'] == 'Diffusion Centrality', 'abs_correlation'].values[0] -
                      comparison.loc[comparison['method'] == 'K-Shell', 'abs_correlation'].values[0])

        print(f"\nWinner: {winner}")
        print(f"DC vs K-Shell difference: {improvement:.4f}")

        # Save comparison
        comp_file = self.output_dir / f"REAL_method_comparison_{relationship_type}.csv"
        comparison.to_csv(comp_file, index=False)
        print(f"Saved comparison to: {comp_file}")

        return comparison

    def analyze_all_relationship_types_real_data(self):
        """
        Analyze all relationship types with REAL data.

        Returns:
            pandas DataFrame: Summary across all relationship types
        """
        relationship_types = ['borrowmoney', 'lendmoney', 'giveadvice', 'allVillageRelationships']

        all_stats = []

        for rel_type in relationship_types:
            print(f"\n{'#'*80}")
            print(f"ANALYZING: {rel_type}")
            print(f"{'#'*80}")

            try:
                _, stats = self.analyze_all_villages_real_data(rel_type)
                if stats:
                    all_stats.append(stats)
            except Exception as e:
                print(f"Error analyzing {rel_type}: {e}")
                import traceback
                traceback.print_exc()

        # Create summary
        if len(all_stats) > 0:
            summary_df = pd.DataFrame(all_stats)

            print(f"\n{'='*80}")
            print(f"SUMMARY: REAL DATA - ALL RELATIONSHIP TYPES")
            print(f"{'='*80}\n")
            print(summary_df.to_string(index=False))

            # Save summary
            summary_file = self.output_dir / "REAL_DATA_dc_correlation_summary.csv"
            summary_df.to_csv(summary_file, index=False)
            print(f"\nSaved summary to: {summary_file}")

            return summary_df
        else:
            print("No data could be analyzed")
            return None


def main():
    """
    Main function to run real data analysis.
    """
    print("="*80)
    print("REAL MICROFINANCE DATA ANALYSIS WITH DIFFUSION CENTRALITY")
    print("="*80)

    analyzer = RealDataDCAnalyzer()

    # Analyze all relationship types
    summary = analyzer.analyze_all_relationship_types_real_data()

    # Compare methods for key relationship types
    print(f"\n\n{'='*80}")
    print("METHOD COMPARISONS WITH REAL DATA")
    print(f"{'='*80}")

    for rel_type in ['borrowmoney', 'allVillageRelationships']:
        analyzer.compare_with_kcore_real_data(rel_type)

    print(f"\n{'='*80}")
    print("REAL DATA ANALYSIS COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
