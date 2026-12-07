import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.loader import DataLoader
import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

class GCNClassifier(nn.Module):
    """Graph convolutional network classifier"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.5):
        super(GCNClassifier, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # GCN layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Classification layer
        self.classifier = nn.Linear(hidden_dim, output_dim)
        
        # Batch normalization
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
    
    def forward(self, x, edge_index, batch=None):
        # Standard graph convolution
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # No activation on the last layer
        x = self.batch_norms[-1](x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Classification
        x = self.classifier(x)
        
        return x

class GATClassifier(nn.Module):
    """Graph attention network classifier"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.5, heads=4):
        super(GATClassifier, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.heads = heads
        
        # GAT layers
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        
        self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        
        # Classification layer
        self.classifier = nn.Linear(hidden_dim, output_dim)
        
        # Batch normalization
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
    
    def forward(self, x, edge_index, batch=None):
        # GAT convolution
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # No activation on the last layer
        x = self.batch_norms[-1](x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Classification
        x = self.classifier(x)
        
        return x

class MLPClassifier(nn.Module):
    """Multilayer perceptron classifier for edgeless graphs"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.5):
        super(MLPClassifier, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # MLP layers
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # Classification layer
        self.classifier = nn.Linear(hidden_dim, output_dim)
        
        # Batch normalization
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
    
    def forward(self, x, edge_index=None, batch=None):
        # MLP forward pass
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # No activation on the last layer
        x = self.batch_norms[-1](x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Classification
        x = self.classifier(x)
        
        return x

class CellGraphClassifier:
    """Cell graph classifier"""
    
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
    
    def load_metadata(self):
        """Load cell metadata"""
        print("Loading cell metadata...")
        
        # Load cell metadata
        metadata_path = os.path.join(self.data_dir, "cell_metadata_edgeless.pkl")
        with open(metadata_path, 'rb') as f:
            self.cell_metadata = pickle.load(f)
        
        print(f"Metadata fields: {list(self.cell_metadata.keys())}")
        print(f"Number of cells: {len(self.cell_metadata['species'])}")
        
        # Analyze available label fields
        self.analyze_labels()
    
    def analyze_labels(self):
        """Analyze available classification labels"""
        print("\n=== Label Analysis ===")
        
        # Tissue labels
        tissue_ids = self.cell_metadata['tissue_ontology_term_id']
        unique_tissue_ids = list(set(tissue_ids))
        print(f"Tissue ontology IDs: {len(unique_tissue_ids)} unique types")
        print(f"Top 10 tissue types: {Counter(tissue_ids).most_common(10)}")
        
        # Development-stage labels
        dev_stage_ids = self.cell_metadata['development_stage_ontology_term_id']
        unique_dev_stage_ids = list(set(dev_stage_ids))
        print(f"\nDevelopment stage ontology IDs: {len(unique_dev_stage_ids)} unique types")
        print(f"Development stage distribution: {Counter(dev_stage_ids).most_common(10)}")
        
        # Sex labels
        sex_ids = self.cell_metadata['sex_ontology_term_id']
        unique_sex_ids = list(set(sex_ids))
        print(f"\nSex ontology IDs: {len(unique_sex_ids)} unique types")
        print(f"Sex distribution: {Counter(sex_ids)}")
        
        # Cell-type labels
        cell_types = self.cell_metadata['cell_type_ontology_term_id']
        unique_cell_types = list(set(cell_types))
        print(f"Cell types: {len(unique_cell_types)} unique types")
        print(f"Top 10 cell types: {Counter(cell_types).most_common(10)}")
        
        # Species labels
        species = self.cell_metadata['species']
        unique_species = list(set(species))
        print(f"\nSpecies: {len(unique_species)} unique species")
        print(f"Species distribution: {Counter(species)}")
        
        # Check for tissue/organ-related fields
        potential_organ_fields = []
        for field in self.cell_metadata.keys():
            if any(keyword in field.lower() for keyword in ['tissue', 'organ', 'anatomical', 'development']):
                potential_organ_fields.append(field)
        
        if potential_organ_fields:
            print(f"\nPotential organ/tissue fields: {potential_organ_fields}")
            for field in potential_organ_fields:
                values = self.cell_metadata[field]
                unique_values = list(set(values))
                print(f"  {field}: {len(unique_values)} unique values")
                if len(unique_values) <= 20:
                    print(f"    Values: {Counter(values).most_common(10)}")
        else:
            print("\nNo obvious organ/tissue fields found. Using species as organ proxy.")
            
        # Store all label information across task types
        self.label_info = {
            'tissue': {
                'field': 'tissue_ontology_term_id',
                'values': tissue_ids,
                'unique': unique_tissue_ids,
                'num_classes': len(unique_tissue_ids)
            },
            'development_stage': {
                'field': 'development_stage_ontology_term_id',
                'values': dev_stage_ids,
                'unique': unique_dev_stage_ids,
                'num_classes': len(unique_dev_stage_ids)
            },
            'sex': {
                'field': 'sex_ontology_term_id',
                'values': sex_ids,
                'unique': unique_sex_ids,
                'num_classes': len(unique_sex_ids)
            },
            'cell_type': {
                'field': 'cell_type_ontology_term_id',
                'values': cell_types,
                'unique': unique_cell_types,
                'num_classes': len(unique_cell_types)
            },
            'organ': {
                'field': 'species',  # Use species as an organ proxy
                'values': species,
                'unique': unique_species,
                'num_classes': len(unique_species)
            }
        }
        
        # Update if a better organ field is found
        if potential_organ_fields:
            # Choose a field with a reasonable number of categories as the organ label
            for field in potential_organ_fields:
                values = self.cell_metadata[field]
                unique_values = list(set(values))
                if 2 <= len(unique_values) <= 50:  # reasonable category count
                    self.label_info['organ'] = {
                        'field': field,
                        'values': values,
                        'unique': unique_values,
                        'num_classes': len(unique_values)
                    }
                    print(f"\nUsing {field} as organ labels ({len(unique_values)} classes)")
                    break
    
    def load_graph(self, graph_type: str) -> Data:
        """Load a graph of the requested type"""
        if graph_type not in self.graph_paths:
            raise ValueError(f"Unknown graph type: {graph_type}")
        
        graph_path = self.graph_paths[graph_type]
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"Graph file not found: {graph_path}")
        
        print(f"Loading {graph_type} graph from {graph_path}")
        graph_data = torch.load(graph_path, map_location='cpu', weights_only=False)
        
        # Handle edgeless graphs
        if graph_data.edge_index is None or graph_data.num_edges == 0:
            # Create an empty edge_index for edgeless graphs
            graph_data.edge_index = torch.empty((2, 0), dtype=torch.long)
            print(f"Graph info: {graph_data.num_nodes} nodes, 0 edges (edgeless graph)")
        else:
            print(f"Graph info: {graph_data.num_nodes} nodes, {graph_data.num_edges} edges")
        
        print(f"Node features shape: {graph_data.x.shape}")
        
        return graph_data
    
    def prepare_labels(self, task_type: str):
        """Prepare classification labels"""
        if task_type not in self.label_info:
            raise ValueError(f"Unknown task type: {task_type}")
        
        label_data = self.label_info[task_type]
        labels = label_data['values']
        
        # Encode labels
        label_encoder = LabelEncoder()
        encoded_labels = label_encoder.fit_transform(labels)
        
        print(f"\n=== {task_type.title()} Classification Labels ===")
        print(f"Field: {label_data['field']}")
        print(f"Number of classes: {label_data['num_classes']}")
        print(f"Label distribution: {Counter(encoded_labels)}")
        
        return torch.tensor(encoded_labels, dtype=torch.long), label_encoder
    
    def create_train_test_split(self, labels, test_size=0.2, val_size=0.1):
        """Create train/validation/test splits"""
        n_samples = len(labels)
        indices = np.arange(n_samples)
        
        # Check sample counts for each class
        unique_labels, counts = np.unique(labels, return_counts=True)
        min_samples_per_class = np.min(counts)
        
        # Disable stratified sampling if any class has fewer than two samples
        if min_samples_per_class < 2:
            print(f"Warning: Some classes have only {min_samples_per_class} sample(s). Using random split instead of stratified split.")
            
            # Use random splitting instead of stratified splitting
            train_idx, temp_idx = train_test_split(
                indices, test_size=test_size + val_size, 
                random_state=42
            )
            
            val_idx, test_idx = train_test_split(
                temp_idx, test_size=test_size/(test_size + val_size),
                random_state=42
            )
        else:
            # Use stratified splitting
            train_idx, temp_idx = train_test_split(
                indices, test_size=test_size + val_size, 
                stratify=labels, random_state=42
            )
            
            val_idx, test_idx = train_test_split(
                temp_idx, test_size=test_size/(test_size + val_size),
                stratify=labels[temp_idx], random_state=42
            )
        
        return train_idx, val_idx, test_idx
    
    def get_model(self, graph_type: str, model_type: str, input_dim: int, output_dim: int, 
                  hidden_dim: int = 128, num_layers: int = 3):
        """Create the model for the graph type and model type"""
        if graph_type == 'edgeless':
            # Use MLP for edgeless graphs
            return MLPClassifier(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers
            )
        elif model_type == 'GCN':
            # Use GCN for biological and random graphs
            return GCNClassifier(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers
            )
        elif model_type == 'GAT':
            # Use GAT for biological and random graphs
            return GATClassifier(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train_model(self, graph_data, labels, train_idx, val_idx, model,
                   epochs=200, lr=0.01, verbose=True, log_every=20):
        """Train the model"""

        # Prepare data
        x = graph_data.x.to(self.device)
        # Safely handle edge_index
        if graph_data.edge_index is not None:
            edge_index = graph_data.edge_index.to(self.device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)

        labels = labels.to(self.device)
        model = model.to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        model.train()
        train_losses = []
        val_accuracies = []
        effective_log_every = max(1, int(log_every))

        for epoch in range(epochs):
            optimizer.zero_grad()

            # Forward pass
            out = model(x, edge_index)
            loss = criterion(out[train_idx], labels[train_idx])

            # Backward pass
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

            # Validation
            if epoch % 20 == 0 or epoch == epochs - 1:
                model.eval()
                with torch.no_grad():
                    val_out = model(x, edge_index)
                    val_pred = val_out[val_idx].argmax(dim=1)
                    val_acc = accuracy_score(labels[val_idx].cpu(), val_pred.cpu())
                    val_accuracies.append(val_acc)

                    if verbose and (epoch % effective_log_every == 0 or epoch == epochs - 1):
                        print(f"Epoch {epoch:3d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}")

                model.train()

        return model, train_losses, val_accuracies
    def evaluate_model(self, model, graph_data, labels, test_idx, label_encoder):
        """Evaluate model performance"""
        model.eval()
        
        x = graph_data.x.to(self.device)
        edge_index = graph_data.edge_index.to(self.device)
        labels = labels.to(self.device)
        
        with torch.no_grad():
            out = model(x, edge_index)
            test_pred = out[test_idx].argmax(dim=1)
            test_acc = accuracy_score(labels[test_idx].cpu(), test_pred.cpu())
            
            # Detailed evaluation report
            y_true = labels[test_idx].cpu().numpy()
            y_pred = test_pred.cpu().numpy()
            
            # Classification report using only classes present in the test set
            unique_labels = np.unique(np.concatenate([y_true, y_pred]))
            target_names = [str(label_encoder.inverse_transform([i])[0]) for i in unique_labels]
            report = classification_report(y_true, y_pred, labels=unique_labels, target_names=target_names, output_dict=True, zero_division=0)
            
            return test_acc, report, y_true, y_pred
    
    def visualize_results(self, results, output_dir):
        """Visualize results"""
        plt.style.use('default')
        
        # Get actual classification tasks and model types
        graph_names = list(results.keys())
        task_names = list(results[graph_names[0]].keys())
        
        # Create comparison plots for each task
        for task in task_names:
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
            
            # Accuracy comparison
            graph_model_names = []
            accuracies = []
            f1_scores = []
            
            for graph_type in graph_names:
                if graph_type == 'edgeless':
                    # Edgeless graphs only use MLP
                    graph_model_names.append(f'{graph_type}_MLP')
                    accuracies.append(results[graph_type][task]['MLP']['accuracy'])
                    f1_scores.append(results[graph_type][task]['MLP']['report']['macro avg']['f1-score'])
                else:
                    # Biological and random graphs use GCN and GAT
                    for model_type in ['GCN', 'GAT']:
                        graph_model_names.append(f'{graph_type}_{model_type}')
                        accuracies.append(results[graph_type][task][model_type]['accuracy'])
                        f1_scores.append(results[graph_type][task][model_type]['report']['macro avg']['f1-score'])
            
            # Accuracy bar plot
            axes[0].bar(range(len(graph_model_names)), accuracies, alpha=0.8)
            axes[0].set_title(f'{task.replace("_", " ").title()} Classification Accuracy')
            axes[0].set_ylabel('Accuracy')
            axes[0].set_xticks(range(len(graph_model_names)))
            axes[0].set_xticklabels(graph_model_names, rotation=45)
            axes[0].set_ylim(0, 1)
            for i, acc in enumerate(accuracies):
                axes[0].text(i, acc + 0.01, f'{acc:.3f}', ha='center')
            
            # F1-score bar plot
            axes[1].bar(range(len(graph_model_names)), f1_scores, alpha=0.8, color='orange')
            axes[1].set_title(f'{task.replace("_", " ").title()} Classification F1-Score')
            axes[1].set_ylabel('F1-Score')
            axes[1].set_xticks(range(len(graph_model_names)))
            axes[1].set_xticklabels(graph_model_names, rotation=45)
            axes[1].set_ylim(0, 1)
            for i, f1 in enumerate(f1_scores):
                axes[1].text(i, f1 + 0.01, f'{f1:.3f}', ha='center')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{task}_classification_results.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Results visualization saved to {output_dir}")
        
        # Print detailed results
        print("\n=== Classification Results Summary ===")
        for graph_type in graph_names:
            print(f"\n{graph_type.upper()} Graph:")
            for task in task_names:
                if graph_type == 'edgeless':
                    acc = results[graph_type][task]['MLP']['accuracy']
                    f1 = results[graph_type][task]['MLP']['report']['macro avg']['f1-score']
                    print(f"  {task.replace('_', ' ').title()} (MLP): Accuracy={acc:.4f}, F1={f1:.4f}")
                else:
                    for model_type in ['GCN', 'GAT']:
                        acc = results[graph_type][task][model_type]['accuracy']
                        f1 = results[graph_type][task][model_type]['report']['macro avg']['f1-score']
                        print(f"  {task.replace('_', ' ').title()} ({model_type}): Accuracy={acc:.4f}, F1={f1:.4f}")
    
    def run_classification_experiments(self):
        """Run classification experiments"""
        print("\n" + "="*60)
        print("Starting GCN/GAT/MLP Classification Experiments")
        print("="*60)
        
        results = {}
        
        # Run experiments for each graph type
        for graph_type in ['biological', 'edgeless', 'random']:
            print(f"\n=== Experimenting with {graph_type} graph ===")
            
            # Load graph
            graph_data = self.load_graph(graph_type)
            
            results[graph_type] = {}
            
            # Determine model types to use
            if graph_type == 'edgeless':
                model_types = ['MLP']
            else:
                model_types = ['GCN', 'GAT']
            
            # Run each classification task
            for task_type in ['tissue', 'development_stage', 'sex']:
                print(f"\n--- {task_type.replace('_', ' ').title()} Classification ---")
                
                # Prepare labels
                labels, label_encoder = self.prepare_labels(task_type)
                train_idx, val_idx, test_idx = self.create_train_test_split(labels.numpy())
                
                results[graph_type][task_type] = {}
                
                # Train and evaluate each model type
                for model_type in model_types:
                    print(f"\nTraining {model_type} for {task_type} classification...")
                    
                    # Create model
                    input_dim = graph_data.x.shape[1]
                    output_dim = len(torch.unique(labels))
                    
                    model = self.get_model(
                        graph_type=graph_type,
                        model_type=model_type,
                        input_dim=input_dim,
                        output_dim=output_dim
                    )
                    
                    # Train the model
                    trained_model, _, _ = self.train_model(
                        graph_data, labels, train_idx, val_idx, model
                    )
                    
                    # Evaluate model
                    acc, report, _, _ = self.evaluate_model(
                        trained_model, graph_data, labels, test_idx, label_encoder
                    )
                    
                    results[graph_type][task_type][model_type] = {
                        'accuracy': acc,
                        'report': report
                    }
                    
                    print(f"{task_type} classification accuracy ({model_type}): {acc:.4f}")
        
        # Save results
        results_path = os.path.join(self.edge_dir, "gcn_gat_mlp_classification_results.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)
        
        # Visualize results
        self.visualize_results(results, self.edge_dir)
        
        # Print summary
        self.print_summary(results)
        
        return results
    
    def print_summary(self, results):
        """Print experiment summary"""
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("="*60)
        
        # Compute average performance by graph type and model
        avg_results = {}
        
        for graph_type in results.keys():
            avg_results[graph_type] = {}
            
            if graph_type == 'edgeless':
                model_types = ['MLP']
            else:
                model_types = ['GCN', 'GAT']
            
            for model_type in model_types:
                accuracies = []
                f1_scores = []
                
                for task in results[graph_type].keys():
                    accuracies.append(results[graph_type][task][model_type]['accuracy'])
                    f1_scores.append(results[graph_type][task][model_type]['report']['macro avg']['f1-score'])
                
                avg_results[graph_type][model_type] = {
                    'avg_accuracy': np.mean(accuracies),
                    'avg_f1': np.mean(f1_scores)
                }
        
        # Print average results
        print("\nAverage Performance Across All Tasks:")
        for graph_type in avg_results.keys():
            print(f"\n{graph_type.upper()} Graph:")
            for model_type in avg_results[graph_type].keys():
                avg_acc = avg_results[graph_type][model_type]['avg_accuracy']
                avg_f1 = avg_results[graph_type][model_type]['avg_f1']
                print(f"  {model_type}: Avg Accuracy={avg_acc:.4f}, Avg F1={avg_f1:.4f}")
        
        # Find the best model
        best_performance = 0
        best_config = None
        
        for graph_type in avg_results.keys():
            for model_type in avg_results[graph_type].keys():
                avg_acc = avg_results[graph_type][model_type]['avg_accuracy']
                if avg_acc > best_performance:
                    best_performance = avg_acc
                    best_config = (graph_type, model_type)
        
        if best_config:
            print(f"\nBest Configuration: {best_config[0]} graph with {best_config[1]} model")
            print(f"Best Average Accuracy: {best_performance:.4f}")

def main():
    # Create classifier instance
    classifier = CellGraphClassifier()
    
    # Run classification experiments
    results = classifier.run_classification_experiments()
    
    print("\nExperiments completed successfully!")

if __name__ == "__main__":
    main()
