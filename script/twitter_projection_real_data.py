"""
twitter_projection_real_data.py
================================
Twitter financial product projection using REAL microfinance adoption patterns.
Based on actual BSS adoption data analyzed with diffusion centrality.

Author: Analysis for Financial Product Diffusion Research
Date: 2024
"""

import os
import sys
import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class TwitterProjectionRealData:
    """
    Twitter projection model using REAL adoption data patterns.
    """

    def __init__(self, credit_results_dir=None, twitter_data_dir=None, output_dir=None):
        """
        Initialize the projection model.

        Args:
            credit_results_dir: Directory with credit product results
            twitter_data_dir: Directory with Twitter data
            output_dir: Directory to save projections
        """
        if credit_results_dir is None:
            self.credit_dir = Path(r"D:\finatech\output\credit_product")
        else:
            self.credit_dir = Path(credit_results_dir)

        if twitter_data_dir is None:
            self.twitter_dir = Path(r"D:\finatech\dataset_of_Higgs_Twitter\Higgs Twitter数据集（Stanford）")
        else:
            self.twitter_dir = Path(twitter_data_dir)

        if output_dir is None:
            self.output_dir = Path(r"D:\finatech\output\credit_product")
        else:
            self.output_dir = Path(output_dir)

        print(f"Twitter Projection (Real Data) initialized")
        print(f"Credit results: {self.credit_dir}")
        print(f"Twitter data: {self.twitter_dir}")
        print(f"Output: {self.output_dir}")

    def load_real_adoption_patterns(self, relationship_type='allVillageRelationships'):
        """
        Load REAL adoption patterns by diffusion centrality quartile.

        Args:
            relationship_type: Type of relationship network

        Returns:
            pandas DataFrame: Adoption rates by quartile
        """
        quartile_file = self.credit_dir / f"REAL_dc_adoption_quartiles_{relationship_type}.csv"

        if not quartile_file.exists():
            raise FileNotFoundError(f"Real adoption quartiles not found: {quartile_file}")

        quartile_df = pd.read_csv(quartile_file)

        print(f"\nLoaded REAL adoption patterns ({relationship_type}):")
        print(quartile_df.to_string(index=False))
        print(f"\nOverall adoption rate: {quartile_df['n_adopted'].sum() / quartile_df['n_total'].sum():.2%}")

        return quartile_df

    def load_twitter_network(self, network_type='mention'):
        """
        Load Twitter network edgelist.

        Args:
            network_type: Type of Twitter network

        Returns:
            networkx.Graph: Twitter network graph
        """
        edgelist_file = self.twitter_dir / f"higgs-{network_type}_network.edgelist"

        if not edgelist_file.exists():
            raise FileNotFoundError(f"Twitter edgelist not found: {edgelist_file}")

        print(f"\nLoading Twitter {network_type} network...")

        # Load edgelist - file has 3 columns (node1, node2, weight)
        # We only need first two columns for unweighted graph
        G = nx.read_edgelist(edgelist_file, create_using=nx.Graph(), nodetype=int, data=False)

        print(f"  Nodes: {G.number_of_nodes():,}")
        print(f"  Edges: {G.number_of_edges():,}")

        return G

    def calculate_twitter_diffusion_centrality(self, G, transmission_prob=0.3):
        """
        Calculate diffusion centrality for Twitter network.

        Args:
            G: NetworkX graph
            transmission_prob: Transmission probability

        Returns:
            dict: Node to diffusion centrality mapping
        """
        print(f"\nCalculating diffusion centrality for Twitter network...")
        print(f"  (This may take a few minutes for large networks)")

        n_nodes = G.number_of_nodes()

        # Use eigenvector centrality approximation for efficiency
        if not nx.is_connected(G):
            # For disconnected graphs, use degree centrality
            print(f"  Warning: Graph not connected, using degree centrality approximation")
            dc_scores = nx.degree_centrality(G)
            dc_scores = {node: score * transmission_prob for node, score in dc_scores.items()}
        else:
            try:
                # Use eigenvector centrality
                eig_centrality = nx.eigenvector_centrality(G, max_iter=1000)
                dc_scores = {node: score * transmission_prob for node, score in eig_centrality.items()}
            except:
                # Fallback to degree centrality
                print(f"  Warning: Eigenvector failed, using degree centrality")
                dc_scores = nx.degree_centrality(G)
                dc_scores = {node: score * transmission_prob for node, score in dc_scores.items()}

        print(f"  Completed. Calculated DC for {len(dc_scores):,} nodes")

        return dc_scores

    def assign_dc_quartiles(self, dc_scores):
        """
        Assign quartiles to diffusion centrality scores.

        Args:
            dc_scores: Dictionary of node -> DC score

        Returns:
            pandas DataFrame: Nodes with DC scores and quartiles
        """
        # Convert to DataFrame
        dc_df = pd.DataFrame([
            {'node': node, 'diffusion_centrality': score}
            for node, score in dc_scores.items()
        ])

        # Calculate quartile thresholds
        q1 = dc_df['diffusion_centrality'].quantile(0.25)
        q2 = dc_df['diffusion_centrality'].quantile(0.50)
        q3 = dc_df['diffusion_centrality'].quantile(0.75)

        print(f"\nTwitter DC Quartile Thresholds:")
        print(f"  Q1 (25%): {q1:.6f}")
        print(f"  Q2 (50%): {q2:.6f}")
        print(f"  Q3 (75%): {q3:.6f}")

        # Assign quartiles
        def assign_quartile(score):
            if score <= q1:
                return 1
            elif score <= q2:
                return 2
            elif score <= q3:
                return 3
            else:
                return 4

        dc_df['dc_quartile'] = dc_df['diffusion_centrality'].apply(assign_quartile)

        return dc_df

    def project_adoption(self, twitter_dc_df, village_quartile_df, scenario='moderate'):
        """
        Project adoption to Twitter using real village patterns.

        Args:
            twitter_dc_df: Twitter DC scores with quartiles
            village_quartile_df: Village adoption rates by quartile
            scenario: 'conservative', 'moderate', or 'optimistic'

        Returns:
            pandas DataFrame: Twitter projection with adoption estimates
        """
        print(f"\n{'='*80}")
        print(f"PROJECTING ADOPTION: {scenario.upper()} SCENARIO")
        print(f"{'='*80}\n")

        # Map village adoption rates to Twitter quartiles
        quartile_adoption_map = {}
        for _, row in village_quartile_df.iterrows():
            quartile_adoption_map[row['dc_quartile']] = row['adoption_rate']

        # Apply scenario multiplier
        if scenario == 'conservative':
            multiplier = 0.5
            print(f"Conservative scenario: 0.5x village rates")
            print(f"  Assumption: Twitter users less receptive than village households")
        elif scenario == 'moderate':
            multiplier = 1.0
            print(f"Moderate scenario: 1.0x village rates")
            print(f"  Assumption: Similar adoption patterns as villages")
        elif scenario == 'optimistic':
            multiplier = 1.5
            print(f"Optimistic scenario: 1.5x village rates")
            print(f"  Assumption: Viral effects amplify adoption")
        else:
            multiplier = 1.0

        # Apply adoption rates to Twitter nodes
        twitter_dc_df['village_adoption_rate'] = twitter_dc_df['dc_quartile'].map(quartile_adoption_map)
        twitter_dc_df['scenario_adoption_rate'] = twitter_dc_df['village_adoption_rate'] * multiplier
        twitter_dc_df['scenario_adoption_rate'] = twitter_dc_df['scenario_adoption_rate'].clip(0, 1)

        # Calculate statistics by quartile
        quartile_summary = twitter_dc_df.groupby('dc_quartile').agg({
            'node': 'count',
            'scenario_adoption_rate': 'mean'
        }).reset_index()

        quartile_summary.columns = ['dc_quartile', 'n_users', 'adoption_rate']
        quartile_summary['projected_adopters'] = (quartile_summary['n_users'] * quartile_summary['adoption_rate']).astype(int)

        print(f"\nProjected Adoption by Quartile:")
        print(quartile_summary.to_string(index=False))

        total_users = len(twitter_dc_df)
        total_adopters = quartile_summary['projected_adopters'].sum()
        overall_rate = total_adopters / total_users

        print(f"\nOVERALL PROJECTION:")
        print(f"  Total Twitter users: {total_users:,}")
        print(f"  Projected adopters: {total_adopters:,}")
        print(f"  Adoption rate: {overall_rate:.2%}")

        return twitter_dc_df, quartile_summary

    def analyze_targeting_strategy(self, twitter_dc_df, quartile_summary):
        """
        Analyze optimal targeting strategy.

        Args:
            twitter_dc_df: Twitter DC scores with projections
            quartile_summary: Summary by quartile

        Returns:
            dict: Targeting strategy analysis
        """
        print(f"\n{'='*80}")
        print(f"TARGETING STRATEGY ANALYSIS")
        print(f"{'='*80}\n")

        total_users = len(twitter_dc_df)

        # Strategy 1: Core Targeting (Top 25% DC)
        top_quartile = quartile_summary[quartile_summary['dc_quartile'] == 4].iloc[0]
        core_users = top_quartile['n_users']
        core_adopters = top_quartile['projected_adopters']
        core_rate = top_quartile['adoption_rate']

        print(f"Strategy 1: CORE TARGETING (Top 25% DC)")
        print(f"  Target users: {core_users:,} (25% of network)")
        print(f"  Expected adopters: {core_adopters:,}")
        print(f"  Conversion rate: {core_rate:.2%}")

        # Strategy 2: Top 50% Targeting
        top_half = quartile_summary[quartile_summary['dc_quartile'].isin([3, 4])]
        top_half_users = top_half['n_users'].sum()
        top_half_adopters = top_half['projected_adopters'].sum()
        top_half_rate = top_half_adopters / top_half_users

        print(f"\nStrategy 2: TOP HALF TARGETING (Top 50% DC)")
        print(f"  Target users: {top_half_users:,} (50% of network)")
        print(f"  Expected adopters: {top_half_adopters:,}")
        print(f"  Conversion rate: {top_half_rate:.2%}")

        # Strategy 3: Uniform (All users)
        overall_adopters = quartile_summary['projected_adopters'].sum()
        overall_rate = overall_adopters / total_users

        print(f"\nStrategy 3: UNIFORM TARGETING (All users)")
        print(f"  Target users: {total_users:,} (100% of network)")
        print(f"  Expected adopters: {overall_adopters:,}")
        print(f"  Conversion rate: {overall_rate:.2%}")

        # Calculate efficiency ratios
        core_efficiency = core_rate / overall_rate
        top_half_efficiency = top_half_rate / overall_rate

        print(f"\nEFFICIENCY COMPARISON (vs uniform):")
        print(f"  Core targeting: {core_efficiency:.2f}x more efficient")
        print(f"  Top half targeting: {top_half_efficiency:.2f}x more efficient")

        # ROI Analysis
        print(f"\nROI ANALYSIS (assuming equal cost per user reached):")
        print(f"  Core strategy ROI: {core_efficiency:.0%} of uniform strategy cost for same conversions")
        print(f"  Top half ROI: {top_half_efficiency:.0%} of uniform strategy cost for same conversions")

        results = {
            'core_users': core_users,
            'core_adopters': core_adopters,
            'core_rate': core_rate,
            'core_efficiency': core_efficiency,
            'top_half_users': top_half_users,
            'top_half_adopters': top_half_adopters,
            'top_half_rate': top_half_rate,
            'top_half_efficiency': top_half_efficiency,
            'overall_adopters': overall_adopters,
            'overall_rate': overall_rate
        }

        return results

    def run_full_projection(self, twitter_network='mention', village_relationship='allVillageRelationships'):
        """
        Run complete Twitter projection analysis.

        Args:
            twitter_network: Twitter network type
            village_relationship: Village relationship type

        Returns:
            dict: Complete projection results
        """
        print(f"\n{'#'*80}")
        print(f"TWITTER PROJECTION WITH REAL DATA")
        print(f"{'#'*80}")
        print(f"Twitter Network: {twitter_network}")
        print(f"Village Pattern: {village_relationship}")
        print(f"{'#'*80}\n")

        # Load real adoption patterns
        village_quartile_df = self.load_real_adoption_patterns(village_relationship)

        # Load Twitter network
        G = self.load_twitter_network(twitter_network)

        # Calculate Twitter DC
        dc_scores = self.calculate_twitter_diffusion_centrality(G)

        # Assign quartiles
        twitter_dc_df = self.assign_dc_quartiles(dc_scores)

        # Save Twitter DC scores
        dc_file = self.output_dir / f"twitter_{twitter_network}_diffusion_centrality.csv"
        twitter_dc_df.to_csv(dc_file, index=False)
        print(f"\nSaved Twitter DC scores to: {dc_file}")

        # Run scenarios
        scenarios = ['conservative', 'moderate', 'optimistic']
        scenario_results = {}

        for scenario in scenarios:
            proj_df, quartile_summary = self.project_adoption(
                twitter_dc_df.copy(),
                village_quartile_df,
                scenario
            )

            # Analyze targeting
            targeting = self.analyze_targeting_strategy(proj_df, quartile_summary)

            # Save projection
            proj_file = self.output_dir / f"REAL_twitter_projection_{twitter_network}_{scenario}.csv"
            quartile_summary.to_csv(proj_file, index=False)
            print(f"\nSaved projection to: {proj_file}")

            scenario_results[scenario] = {
                'projection': proj_df,
                'quartile_summary': quartile_summary,
                'targeting': targeting
            }

        # Create comparison summary
        self.create_scenario_comparison(scenario_results, twitter_network)

        print(f"\n{'='*80}")
        print(f"PROJECTION COMPLETE")
        print(f"{'='*80}")

        return scenario_results

    def create_scenario_comparison(self, scenario_results, twitter_network):
        """
        Create comparison across scenarios.

        Args:
            scenario_results: Dictionary of scenario results
            twitter_network: Twitter network type
        """
        print(f"\n{'='*80}")
        print(f"SCENARIO COMPARISON")
        print(f"{'='*80}\n")

        comparison_data = []

        for scenario, results in scenario_results.items():
            targeting = results['targeting']

            comparison_data.append({
                'scenario': scenario,
                'overall_rate': targeting['overall_rate'],
                'overall_adopters': targeting['overall_adopters'],
                'core_rate': targeting['core_rate'],
                'core_efficiency': targeting['core_efficiency'],
                'top_half_rate': targeting['top_half_rate'],
                'top_half_efficiency': targeting['top_half_efficiency']
            })

        comparison_df = pd.DataFrame(comparison_data)

        print("Scenario Comparison:")
        print(comparison_df.to_string(index=False))

        # Save comparison
        comp_file = self.output_dir / f"REAL_scenario_comparison_{twitter_network}.csv"
        comparison_df.to_csv(comp_file, index=False)
        print(f"\nSaved comparison to: {comp_file}")


def main():
    """
    Main function to run Twitter projection with real data.
    """
    print("="*80)
    print("TWITTER FINANCIAL PRODUCT PROJECTION - REAL DATA")
    print("="*80)

    projector = TwitterProjectionRealData()

    # Run projection for Twitter networks
    twitter_networks = ['mention', 'reply']

    for network in twitter_networks:
        try:
            results = projector.run_full_projection(
                twitter_network=network,
                village_relationship='allVillageRelationships'
            )
        except Exception as e:
            print(f"\nError projecting to {network}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*80}")
    print("ALL PROJECTIONS COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
