"""
load_credit_network.py
=====================
Data loading module for Karnataka credit product diffusion dataset.
Loads adjacency matrices, demographics, and microfinance participation data.

Author: Analysis for Financial Product Diffusion Research
Date: 2024
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class CreditNetworkLoader:
    """
    Loader for Karnataka microfinance social network data.
    Handles 75 villages (1-77, excluding 13 and 22) with multiple relationship types.
    """

    def __init__(self, base_path=None):
        """
        Initialize the loader with base path to dataset.

        Args:
            base_path: Path to the dataset root. If None, uses default location.
        """
        if base_path is None:
            self.base_path = Path(r"D:\finatech\dataset_of_credit_product\小额信贷扩散数据（Harvard）")
        else:
            self.base_path = Path(base_path)

        self.network_data_path = self.base_path / "Data" / "1. Network Data"
        self.adj_matrix_path = self.network_data_path / "Adjacency Matrices"
        self.adj_key_path = self.network_data_path / "Adjacency Matrix Keys"
        self.demographics_path = self.base_path / "Data" / "2. Demographics and Outcomes"

        # Valid village IDs (1-77 excluding 13 and 22)
        self.village_ids = [i for i in range(1, 78) if i not in [13, 22]]

        # Relationship types available
        self.relationship_types_HH = [
            'borrowmoney',
            'lendmoney',
            'giveadvice',
            'helpdecision',
            'keroricecome',
            'keroricego',
            'medic',
            'rel',
            'nonrel',
            'templecompany',
            'visitcome',
            'visitgo',
            'allVillageRelationships',
            'andRelationships'
        ]

        print(f"Credit Network Loader initialized")
        print(f"Base path: {self.base_path}")
        print(f"Number of villages: {len(self.village_ids)}")

    def load_adjacency_matrix(self, village_id, relationship_type='allVillageRelationships', level='HH'):
        """
        Load adjacency matrix for a specific village and relationship type.

        Args:
            village_id: Village number (1-77, excluding 13, 22)
            relationship_type: Type of relationship (default: 'allVillageRelationships')
            level: 'HH' for household level, or individual level (default: 'HH')

        Returns:
            numpy array: Adjacency matrix
        """
        if village_id not in self.village_ids:
            raise ValueError(f"Invalid village ID: {village_id}. Must be 1-77 excluding 13, 22.")

        # Construct filename
        if level == 'HH':
            filename = f"adj_{relationship_type}_HH_vilno_{village_id}.csv"
        else:
            filename = f"adj_{relationship_type}_vilno_{village_id}.csv"

        filepath = self.adj_matrix_path / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Adjacency matrix not found: {filepath}")

        # Load CSV without header (raw adjacency matrix)
        adj_matrix = pd.read_csv(filepath, header=None).values

        return adj_matrix

    def load_adjacency_key(self, village_id, level='HH'):
        """
        Load the key mapping row/column indices to household/individual IDs.

        Args:
            village_id: Village number
            level: 'HH' for household level

        Returns:
            pandas DataFrame: Mapping of indices to IDs
        """
        if level == 'HH':
            filename = f"key_HH_vilno_{village_id}.csv"
        else:
            filename = f"key_vilno_{village_id}.csv"

        filepath = self.adj_key_path / filename

        if not filepath.exists():
            print(f"Warning: Key file not found: {filepath}")
            return None

        # Load key file
        key_df = pd.read_csv(filepath)

        return key_df

    def load_all_village_networks(self, relationship_type='allVillageRelationships', level='HH', verbose=True):
        """
        Load adjacency matrices for all villages for a specific relationship type.

        Args:
            relationship_type: Type of relationship
            level: 'HH' for household level
            verbose: Print progress

        Returns:
            dict: Dictionary mapping village_id to adjacency matrix
        """
        networks = {}

        if verbose:
            print(f"\nLoading {relationship_type} networks for all villages...")

        failed_villages = []

        for village_id in self.village_ids:
            try:
                adj_matrix = self.load_adjacency_matrix(village_id, relationship_type, level)
                networks[village_id] = adj_matrix
                if verbose and village_id % 10 == 0:
                    print(f"  Loaded village {village_id}...")
            except Exception as e:
                failed_villages.append(village_id)
                if verbose:
                    print(f"  Failed to load village {village_id}: {e}")

        if verbose:
            print(f"Successfully loaded {len(networks)} villages")
            if failed_villages:
                print(f"Failed villages: {failed_villages}")

        return networks

    def load_household_characteristics(self):
        """
        Load household demographic and microfinance participation data.

        Returns:
            pandas DataFrame: Household characteristics including MF participation
        """
        filepath = self.demographics_path / "household_characteristics.dta"

        if not filepath.exists():
            raise FileNotFoundError(f"Household characteristics file not found: {filepath}")

        # Load Stata file
        hh_data = pd.read_stata(filepath)

        print(f"Loaded household characteristics: {len(hh_data)} households")

        return hh_data

    def load_individual_characteristics(self):
        """
        Load individual demographic data.

        Returns:
            pandas DataFrame: Individual characteristics
        """
        filepath = self.demographics_path / "individual_characteristics.dta"

        if not filepath.exists():
            raise FileNotFoundError(f"Individual characteristics file not found: {filepath}")

        # Load Stata file
        ind_data = pd.read_stata(filepath)

        print(f"Loaded individual characteristics: {len(ind_data)} individuals")

        return ind_data

    def get_village_info(self, village_id, relationship_type='allVillageRelationships'):
        """
        Get comprehensive information about a village network.

        Args:
            village_id: Village number
            relationship_type: Type of relationship

        Returns:
            dict: Network statistics and information
        """
        adj_matrix = self.load_adjacency_matrix(village_id, relationship_type)

        n_nodes = adj_matrix.shape[0]
        n_edges = np.sum(adj_matrix) // 2  # Divide by 2 for undirected
        density = n_edges / (n_nodes * (n_nodes - 1) / 2) if n_nodes > 1 else 0

        # Degree distribution
        degrees = np.sum(adj_matrix, axis=1)

        info = {
            'village_id': village_id,
            'n_nodes': n_nodes,
            'n_edges': int(n_edges),
            'density': density,
            'avg_degree': np.mean(degrees),
            'max_degree': np.max(degrees),
            'min_degree': np.min(degrees),
            'relationship_type': relationship_type
        }

        return info

    def get_all_villages_summary(self, relationship_type='allVillageRelationships'):
        """
        Get summary statistics for all villages.

        Args:
            relationship_type: Type of relationship

        Returns:
            pandas DataFrame: Summary statistics for all villages
        """
        summaries = []

        print(f"\nGenerating summary for all villages ({relationship_type})...")

        for village_id in self.village_ids:
            try:
                info = self.get_village_info(village_id, relationship_type)
                summaries.append(info)
            except Exception as e:
                print(f"  Warning: Could not process village {village_id}: {e}")

        summary_df = pd.DataFrame(summaries)

        return summary_df


def test_loader():
    """Test function to verify data loading works correctly."""
    print("="*80)
    print("TESTING CREDIT NETWORK LOADER")
    print("="*80)

    # Initialize loader
    loader = CreditNetworkLoader()

    # Test 1: Load a single adjacency matrix
    print("\nTest 1: Loading single adjacency matrix (Village 1, All Relationships)...")
    try:
        adj_matrix = loader.load_adjacency_matrix(1, 'allVillageRelationships')
        print(f"  Success! Matrix shape: {adj_matrix.shape}")
        print(f"  Number of edges: {np.sum(adj_matrix) // 2}")
    except Exception as e:
        print(f"  Failed: {e}")

    # Test 2: Load adjacency key
    print("\nTest 2: Loading adjacency key for Village 1...")
    try:
        key_df = loader.load_adjacency_key(1)
        if key_df is not None:
            print(f"  Success! Key shape: {key_df.shape}")
            print(f"  Key columns: {key_df.columns.tolist()}")
        else:
            print(f"  No key file found")
    except Exception as e:
        print(f"  Failed: {e}")

    # Test 3: Load household characteristics
    print("\nTest 3: Loading household characteristics...")
    try:
        hh_data = loader.load_household_characteristics()
        print(f"  Success! {len(hh_data)} households loaded")
        print(f"  Columns: {hh_data.columns.tolist()[:10]}...")  # First 10 columns
    except Exception as e:
        print(f"  Failed: {e}")

    # Test 4: Load a few villages for different relationship types
    print("\nTest 4: Loading multiple relationship types for Village 1...")
    test_relationships = ['borrowmoney', 'lendmoney', 'giveadvice']
    for rel_type in test_relationships:
        try:
            adj_matrix = loader.load_adjacency_matrix(1, rel_type)
            print(f"  {rel_type}: {adj_matrix.shape}, edges={np.sum(adj_matrix)//2}")
        except Exception as e:
            print(f"  {rel_type}: Failed - {e}")

    # Test 5: Get village info
    print("\nTest 5: Getting comprehensive village info...")
    try:
        info = loader.get_village_info(1)
        print(f"  Village 1 info:")
        for key, value in info.items():
            print(f"    {key}: {value}")
    except Exception as e:
        print(f"  Failed: {e}")

    print("\n" + "="*80)
    print("TESTING COMPLETE")
    print("="*80)


if __name__ == "__main__":
    # Run tests when script is executed directly
    test_loader()
