import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GATConv
import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

class GCNFeatureExtractor(nn.Module):
    """GCN feature extractor"""
    def __init__(self, input_dim, hidden_dim=64, output_dim=64):
        super().__init__()
        self.gcn1 = GCNConv(input_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x, edge_index):
        x = F.relu(self.gcn1(x, edge_index))
        x = self.dropout(x)
        x = self.gcn2(x, edge_index)
        return x

class GATFeatureExtractor(nn.Module):
    """GAT feature extractor"""
    def __init__(self, input_dim, hidden_dim=64, output_dim=64, heads=4):
        super().__init__()
        # Keep the parameter count similar to GCN
        self.gat1 = GATConv(input_dim, hidden_dim // heads, heads=heads, dropout=0.2)
        self.gat2 = GATConv(hidden_dim, output_dim, heads=1, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x, edge_index):
        x = F.relu(self.gat1(x, edge_index))
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        return x

class MLPFeatureExtractor(nn.Module):
    """MLP feature extractor for edgeless graphs"""
    def __init__(self, input_dim, hidden_dim=64, output_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x, edge_index=None):
        return self.mlp(x)

class TrueZeroShotPredictor:
    """True zero-shot cell-type predictor"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.edge_dir = os.path.join(data_dir, "edge_level_emprical_analysis")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Graph file paths
        self.graph_paths = {
            'biological': os.path.join(self.edge_dir, "biological_cell_graph.pt"),
            'edgeless': os.path.join(self.edge_dir, "edgeless_cell_graph.pt"),
            'random': os.path.join(self.edge_dir, "random_cell_graph.pt")
        }
        
        # Load metadata
        self.load_metadata()
        
        # Result storage
        self.results = {}
    
    def load_metadata(self):
        """Load cell metadata"""
        print("Loading cell metadata...")
        
        metadata_path = os.path.join(self.data_dir, "cell_metadata_edgeless.pkl")
        with open(metadata_path, 'rb') as f:
            self.cell_metadata = pickle.load(f)
        
        print(f"Metadata fields: {list(self.cell_metadata.keys())}")
        print(f"Number of cells: {len(self.cell_metadata['species'])}")
        
        # Analyze label distributions
        self.analyze_labels()
    
    def analyze_labels(self):
        """Analyze label distributions for zero-shot setup"""
        print("\n=== Label Analysis for Zero-Shot Setup ===")
        
        # Cell-type analysis
        cell_types = self.cell_metadata['cell_type_ontology_term_id']
        self.cell_type_counts = Counter(cell_types)
        print(f"Total cell types: {len(self.cell_type_counts)}")
        print(f"Top 10 cell types: {self.cell_type_counts.most_common(10)}")
        
        # Species analysis
        species = self.cell_metadata['species']
        self.species_counts = Counter(species)
        print(f"Species: {list(self.species_counts.keys())}")
        print(f"Species distribution: {self.species_counts}")
        
        # Organ analysis
        organs = self.cell_metadata['tissue_ontology_term_id']
        self.organ_counts = Counter(organs)
        print(f"Total organ types: {len(self.organ_counts)}")
        print(f"Top 10 organ types: {self.organ_counts.most_common(10)}")
        
        # Development-stage analysis
        dev_stages = self.cell_metadata['development_stage_ontology_term_id']
        self.dev_stage_counts = Counter(dev_stages)
        print(f"Total development stages: {len(self.dev_stage_counts)}")
        print(f"Top 10 development stages: {self.dev_stage_counts.most_common(10)}")
        
        # Sex analysis
        if 'sex_ontology_term_id' in self.cell_metadata:
            sex_labels = self.cell_metadata['sex_ontology_term_id']
            self.sex_counts = Counter(sex_labels)
            print(f"Total sex categories: {len(self.sex_counts)}")
            print(f"Sex distribution: {self.sex_counts.most_common()}")
        else:
            print("No sex information available in metadata")
    
    def create_zero_shot_split(self, task_type='cell_type', seen_ratio=0.6):
        """Create a true zero-shot split: seen classes are used for training and unseen classes for testing"""
        print(f"\n=== Creating Zero-Shot Split for {task_type} ===")
        
        if task_type == 'cell_type':
            labels = self.cell_metadata['cell_type_ontology_term_id']
            label_counts = self.cell_type_counts
        elif task_type == 'organ' or task_type == 'tissue':
            labels = self.cell_metadata['tissue_ontology_term_id']
            label_counts = self.organ_counts
        elif task_type == 'development_stage':
            labels = self.cell_metadata['development_stage_ontology_term_id']
            label_counts = self.dev_stage_counts
        elif task_type == 'sex':
            labels = self.cell_metadata['sex_ontology_term_id']
            # Create sex_counts temporarily if missing
            if not hasattr(self, 'sex_counts'):
                from collections import Counter
                self.sex_counts = Counter(labels)
            label_counts = self.sex_counts
            
            # Use a special split strategy for the sex task
            return self._create_sex_zero_shot_split(labels, label_counts, seen_ratio)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
        
        # Get all unique classes
        unique_labels = list(label_counts.keys())
        
        # Sort by sample count so seen and unseen classes have enough samples
        sorted_labels = sorted(unique_labels, key=lambda x: label_counts[x], reverse=True)
        
        # Choose seen classes for training and unseen classes for zero-shot testing
        n_seen = max(1, int(len(sorted_labels) * seen_ratio))
        seen_classes = set(sorted_labels[:n_seen])
        unseen_classes = set(sorted_labels[n_seen:])
        
        print(f"Total classes: {len(unique_labels)}")
        print(f"Seen classes: {len(seen_classes)} (for training)")
        print(f"Unseen classes: {len(unseen_classes)} (for zero-shot testing)")
        print(f"Seen classes: {list(seen_classes)[:5]}...")
        print(f"Unseen classes: {list(unseen_classes)[:5]}...")
        
        # Create indices
        seen_indices = []
        unseen_indices = []
        
        for i, label in enumerate(labels):
            if label in seen_classes:
                seen_indices.append(i)
            elif label in unseen_classes:
                unseen_indices.append(i)
        
        print(f"Seen samples: {len(seen_indices)}")
        print(f"Unseen samples: {len(unseen_indices)}")
        
        # Encode labels
        seen_label_encoder = LabelEncoder()
        seen_labels_encoded = seen_label_encoder.fit_transform([labels[i] for i in seen_indices])
        
        unseen_label_encoder = LabelEncoder()
        unseen_labels_encoded = unseen_label_encoder.fit_transform([labels[i] for i in unseen_indices])
        
        return {
            'seen_indices': seen_indices,
            'unseen_indices': unseen_indices,
            'seen_labels': seen_labels_encoded,
            'unseen_labels': unseen_labels_encoded,
            'seen_label_encoder': seen_label_encoder,
            'unseen_label_encoder': unseen_label_encoder,
            'seen_classes': seen_classes,
            'unseen_classes': unseen_classes
        }
    
    def _create_sex_zero_shot_split(self, labels, label_counts, seen_ratio=0.6):
        """Create a special zero-shot split strategy for the sex task:
        Show the model part of sex A, then classify the remaining sex A samples and sex B.
        """
        print("Using special sex zero-shot split strategy...")
        
        # Get all sex classes
        unique_sexes = list(label_counts.keys())
        print(f"Available sex categories: {unique_sexes}")
        print(f"Sex distribution: {label_counts}")
        
        if len(unique_sexes) < 2:
            print("Warning: Less than 2 sex categories available")
            # Use the standard split if only one sex is present
            seen_classes = set(unique_sexes)
            unseen_classes = set()
        else:
            # Use the sex with the most samples as sex A
            sex_A = max(unique_sexes, key=lambda x: label_counts[x])
            sex_B_and_others = [sex for sex in unique_sexes if sex != sex_A]
            
            print(f"Sex A (partial training): {sex_A} ({label_counts[sex_A]} samples)")
            print(f"Sex B and others (testing): {sex_B_and_others}")
            
            # Get all sample indices for sex A
            sex_A_indices = [i for i, label in enumerate(labels) if label == sex_A]
            
            # Split sex A samples by seen_ratio
            import random
            random.shuffle(sex_A_indices)
            n_seen_A = max(1, int(len(sex_A_indices) * seen_ratio))
            
            seen_indices = sex_A_indices[:n_seen_A]  # Part of sex A is used for training
            unseen_indices = sex_A_indices[n_seen_A:]  # Remaining sex A samples are used for testing
            
            # Add all samples from other sexes to the test set
            for sex in sex_B_and_others:
                other_sex_indices = [i for i, label in enumerate(labels) if label == sex]
                unseen_indices.extend(other_sex_indices)
            
            # Set seen and unseen classes; seen_classes contains only sex A, while testing includes all sexes
            seen_classes = {sex_A}
            unseen_classes = set(sex_B_and_others)
        
        print(f"Seen samples (Sex A partial): {len(seen_indices)}")
        print(f"Unseen samples (Sex A remaining + others): {len(unseen_indices)}")
        
        if len(seen_indices) == 0 or len(unseen_indices) == 0:
            print("Warning: Empty seen or unseen set")
            return {
                'seen_indices': [],
                'unseen_indices': [],
                'seen_labels': np.array([]),
                'unseen_labels': np.array([]),
                'seen_label_encoder': LabelEncoder(),
                'unseen_label_encoder': LabelEncoder(),
                'seen_classes': set(),
                'unseen_classes': set()
            }
        
        # Encode labels
        seen_label_encoder = LabelEncoder()
        seen_labels_encoded = seen_label_encoder.fit_transform([labels[i] for i in seen_indices])
        
        # For unseen labels, include all sex classes
        unseen_label_encoder = LabelEncoder()
        unseen_labels_encoded = unseen_label_encoder.fit_transform([labels[i] for i in unseen_indices])
        
        return {
            'seen_indices': seen_indices,
            'unseen_indices': unseen_indices,
            'seen_labels': seen_labels_encoded,
            'unseen_labels': unseen_labels_encoded,
            'seen_label_encoder': seen_label_encoder,
            'unseen_label_encoder': unseen_label_encoder,
            'seen_classes': seen_classes,
            'unseen_classes': unseen_classes
        }
    
    def get_model(self, model_type, input_dim, hidden_dim=64, output_dim=64):
        """Create a model for the requested model type"""
        if model_type == 'GCN':
            return GCNFeatureExtractor(input_dim, hidden_dim, output_dim)
        elif model_type == 'GAT':
            return GATFeatureExtractor(input_dim, hidden_dim, output_dim)
        elif model_type == 'MLP':
            return MLPFeatureExtractor(input_dim, hidden_dim, output_dim)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train_neural_feature_extractor(self, graph_data, split_info, model_type, epochs=100, verbose=True, log_every=20):
        """Train the neural-network feature extractor"""
        print(f"\nTraining {model_type} feature extractor...")

        # Get model
        input_dim = graph_data.x.shape[1]
        model = self.get_model(model_type, input_dim)
        model = model.to(self.device)

        # Prepare data
        graph_data = graph_data.to(self.device)
        seen_indices = torch.tensor(split_info['seen_indices'], dtype=torch.long).to(self.device)
        seen_labels = torch.tensor(split_info['seen_labels'], dtype=torch.long).to(self.device)

        # Optimizer and loss function
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()

        # Create classifier
        classifier = nn.Linear(64, len(split_info['seen_label_encoder'].classes_)).to(self.device)
        classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=0.01)
        effective_log_every = max(1, int(log_every))

        # Training loop
        model.train()
        classifier.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            classifier_optimizer.zero_grad()

            # Forward pass
            if model_type == 'MLP':
                features = model(graph_data.x)
            else:
                features = model(graph_data.x, graph_data.edge_index)

            # Train only on seen-class data
            seen_features = features[seen_indices]
            logits = classifier(seen_features)
            loss = criterion(logits, seen_labels)

            loss.backward()
            optimizer.step()
            classifier_optimizer.step()

            if verbose and (epoch % effective_log_every == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

        # Extract features
        model.eval()
        with torch.no_grad():
            if model_type == 'MLP':
                all_features = model(graph_data.x)
            else:
                all_features = model(graph_data.x, graph_data.edge_index)

        return all_features.cpu().numpy()
    def extract_features_with_neural_networks(self, graph_data, split_info, model_type, epochs=100, verbose=True, log_every=20):
        """Extract features with the neural network"""
        features = self.train_neural_feature_extractor(
            graph_data,
            split_info,
            model_type,
            epochs=epochs,
            verbose=verbose,
            log_every=log_every,
        )

        # Standardize features
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features)

        return features_normalized, scaler
    def compute_class_prototypes(self, features, labels, label_encoder):
        """Compute one prototype centroid for each class"""
        prototypes = {}
        
        for class_idx in range(len(label_encoder.classes_)):
            class_mask = (labels == class_idx)
            if np.sum(class_mask) > 0:
                class_features = features[class_mask]
                prototype = np.mean(class_features, axis=0)
                prototypes[class_idx] = prototype
        
        return prototypes
    
    def zero_shot_predict_nearest_prototype(self, unseen_features, seen_prototypes):
        """Predict zero-shot labels with nearest prototypes"""
        if not seen_prototypes:
            return np.asarray([], dtype=np.int64)
        class_indices = np.asarray(sorted(seen_prototypes), dtype=np.int64)
        prototype_matrix = np.stack(
            [seen_prototypes[int(class_idx)] for class_idx in class_indices],
            axis=0,
        )
        similarities = cosine_similarity(unseen_features, prototype_matrix)
        return class_indices[np.argmax(similarities, axis=1)]
    
    def evaluate_zero_shot_prediction(self, predictions, true_labels, method_name):
        """Evaluate zero-shot predictions"""
        from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score
        
        # Compute clustering-quality metrics
        if len(set(predictions)) > 1:  # Ensure there are multiple clusters
            ari = adjusted_rand_score(true_labels, predictions)
            ami = adjusted_mutual_info_score(true_labels, predictions)
            nmi = normalized_mutual_info_score(true_labels, predictions)
        else:
            ari = 0.0
            ami = 0.0
            nmi = 0.0
        
        results = {
            'method': method_name,
            'n_predicted_classes': len(set(predictions)),
            'n_true_classes': len(set(true_labels)),
            'adjusted_rand_index': ari,
            'adjusted_mutual_info': ami,
            'normalized_mutual_info': nmi,
            'predictions': predictions,
            'true_labels': true_labels
        }
        
        print(f"{method_name} Results:")
        print(f"  Predicted classes: {results['n_predicted_classes']}")
        print(f"  True classes: {results['n_true_classes']}")
        print(f"  Adjusted Rand Index: {ari:.4f}")
        print(f"  Adjusted Mutual Info: {ami:.4f}")
        print(f"  Normalized Mutual Info: {nmi:.4f}")
        
        return results
    
    def train_and_evaluate_metrics(self, graph_data, split_info, model_type, epochs=100, verbose=True, log_every=20):
        """Train and evaluate zero-shot performance, returning ARI/AMI/NMI metrics."""
        try:
            # Extract features with the neural network
            features_normalized, scaler = self.extract_features_with_neural_networks(
                graph_data,
                split_info,
                model_type,
                epochs=epochs,
                verbose=verbose,
                log_every=log_every,
            )

            # Get seen and unseen features
            seen_features = features_normalized[split_info['seen_indices']]
            unseen_features = features_normalized[split_info['unseen_indices']]

            # Compute prototypes for seen classes
            seen_prototypes = self.compute_class_prototypes(
                seen_features, split_info['seen_labels'], split_info['seen_label_encoder']
            )

            # Predict zero-shot labels with nearest prototypes
            prototype_predictions = self.zero_shot_predict_nearest_prototype(
                unseen_features, seen_prototypes
            )

            # Evaluate predictions
            eval_results = self.evaluate_zero_shot_prediction(
                prototype_predictions, split_info['unseen_labels'],
                f"{model_type} Nearest Prototype"
            )

            return {
                'ari': float(eval_results['adjusted_rand_index']),
                'ami': float(eval_results['adjusted_mutual_info']),
                'nmi': float(eval_results['normalized_mutual_info']),
                'n_predicted_classes': int(eval_results['n_predicted_classes']),
                'n_true_classes': int(eval_results['n_true_classes']),
            }

        except Exception as e:
            print(f"Error in {model_type} zero-shot evaluation: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'ari': 0.0,
                'ami': 0.0,
                'nmi': 0.0,
                'n_predicted_classes': 0,
                'n_true_classes': 0,
            }

    def train_and_evaluate(self, graph_data, split_info, model_type, epochs=100, verbose=True, log_every=20):
        """Train and evaluate zero-shot performance, returning the ARI score"""
        try:
            metrics = self.train_and_evaluate_metrics(
                graph_data,
                split_info,
                model_type,
                epochs=epochs,
                verbose=verbose,
                log_every=log_every,
            )
            return float(metrics['ari'])
        except Exception as e:
            print(f"Error in {model_type} zero-shot evaluation: {str(e)}")
            import traceback
            traceback.print_exc()
            return 0.0
    def run_multi_task_zero_shot_experiments(self, graph_data, quick_eval=True):
        """Run multi-task zero-shot experiments"""
        print("\n=== Running Multi-Task Zero-Shot Experiments ===")
        
        task_types = ['cell_type', 'organ', 'development_stage']
        results = {}
        
        for task_type in task_types:
            print(f"\n--- Evaluating {task_type} zero-shot ---")
            
            try:
                # Create zero-shot split
                split_info = self.create_zero_shot_split(
                    task_type=task_type, seen_ratio=0.6
                )
                
                # Check for enough data and class diversity
                if (len(split_info['seen_indices']) == 0 or 
                    len(split_info['unseen_indices']) == 0 or
                    len(split_info['seen_classes']) < 3 or
                    len(split_info['unseen_classes']) < 2):
                    print(f"Insufficient data or diversity for {task_type} task")
                    print(f"  Seen classes: {len(split_info.get('seen_classes', []))}")
                    print(f"  Unseen classes: {len(split_info.get('unseen_classes', []))}")
                    results[task_type] = {'MLP': 0.0, 'GCN': 0.0, 'GAT': 0.0}
                    continue
                
                # Ensure graph_data has a valid edge_index
                if graph_data.edge_index is None or graph_data.edge_index.size(1) == 0:
                    # Create an empty edge_index for MLP
                    graph_data.edge_index = torch.empty((2, 0), dtype=torch.long)
                
                # Evaluate different models
                task_results = {}
                
                # Adjust epoch count based on quick_eval
                epochs = 60 if quick_eval else 200
                
                # MLP (for edgeless graphs)
                mlp_accuracy = self.train_and_evaluate(
                    graph_data, split_info, 'MLP', epochs=epochs
                )
                task_results['MLP'] = mlp_accuracy
                
                # Evaluate GCN and GAT when edges are present
                if graph_data.edge_index.size(1) > 0:
                    gcn_accuracy = self.train_and_evaluate(
                        graph_data, split_info, 'GCN', epochs=epochs
                    )
                    task_results['GCN'] = gcn_accuracy
                    
                    gat_accuracy = self.train_and_evaluate(
                        graph_data, split_info, 'GAT', epochs=epochs
                    )
                    task_results['GAT'] = gat_accuracy
                else:
                    task_results['GCN'] = 0.0
                    task_results['GAT'] = 0.0
                
                results[task_type] = task_results
                print(f"{task_type} zero-shot results: {task_results}")
                
            except Exception as e:
                print(f"Error in {task_type} zero-shot evaluation: {str(e)}")
                import traceback
                traceback.print_exc()
                results[task_type] = {'MLP': 0.0, 'GCN': 0.0, 'GAT': 0.0}
        
        return results

if __name__ == "__main__":
    print("Starting Multi-Task Zero-Shot Cell Prediction Experiments...")
    
    predictor = TrueZeroShotPredictor()
    
    # Load the edgeless graph for testing
    edgeless_graph_path = os.path.join("data", "edge_level_emprical_analysis", "edgeless_cell_graph.pt")
    graph_data = torch.load(edgeless_graph_path, weights_only=False, map_location='cpu')
    
    # Run multi-task zero-shot experiments
    results = predictor.run_multi_task_zero_shot_experiments(graph_data, quick_eval=False)
    
    print("\n=== Multi-Task Zero-Shot Results Summary ===")
    for task_type, task_results in results.items():
        print(f"\n{task_type.upper()} Task:")
        for model_type, score in task_results.items():
            print(f"  {model_type}: {score:.4f}")
    
    print("\nExperiment finished.")
    print("\nModel architecture notes:")
    print("- Biological graph: uses GCN and GAT")
    print("- Random graph: uses GCN and GAT")
    print("- Edgeless graph: uses MLP")
    print("\nSupported task types:")
    print("- cell_type: cell-type classification")
    print("- organ: organ classification")
    print("- development_stage: development-stage classification")
