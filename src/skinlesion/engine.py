import torch
from torchmetrics.classification import MulticlassRecall, MulticlassF1Score, MulticlassConfusionMatrix
import skinlesion.config as config
from collections import defaultdict
from tqdm.auto import tqdm

def train_one_epoch(model, optimizer, loader, criterion, device)-> dict:
    
    model.train()
    running_loss = 0.0
    correct = 0
    
    weights = criterion.weight
    
    total_weight = 0.0
    total = 0
    metrics = {}
    
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        if weights is not None:
            batch_weight = weights[labels].sum().item()
        else:
            batch_weight = labels.size(0)
        running_loss += loss.item() * batch_weight
        predicted = outputs.argmax(dim = 1)
        total_weight += batch_weight
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    train_loss = running_loss / total_weight
    train_acc = correct / total
    metrics['loss'] = train_loss
    metrics['accuracy'] = train_acc
    
    return metrics
    
def evaluate(model, loader, criterion, device, labels_str = config.CLASS_NAMES)-> dict:
    num_classes = len(labels_str)
    weights = criterion.weight
    model.eval()
    
    val_loss = 0.0
    val_correct = 0
    val_total_weight = 0.0
    val_total = 0
    macro_recall = MulticlassRecall(num_classes=num_classes, average='macro').to(device)
    macro_f1 = MulticlassF1Score(num_classes=num_classes, average='macro').to(device)
    per_class_recall = MulticlassRecall(num_classes=num_classes, average=None).to(device)
    c_matrix = MulticlassConfusionMatrix(num_classes=num_classes).to(device)
    
    metrics = {}
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if weights is not None:
                batch_weight = weights[labels].sum().item()
            else:
                batch_weight = labels.size(0)
            
            val_loss += loss.item() * batch_weight
            predicted = outputs.argmax(dim = 1)
            val_total_weight += batch_weight
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            
            macro_recall.update(predicted, labels)
            macro_f1.update(predicted, labels)
            per_class_recall.update(predicted, labels)
            c_matrix.update(predicted, labels)
        
        val_loss /= val_total_weight
        val_acc = val_correct / val_total
        
        metrics['loss'] = val_loss
        metrics['accuracy'] = val_acc
        metrics['macro_recall'] = macro_recall.compute().item()
        metrics['macro_f1'] = macro_f1.compute().item()
        
        metrics['per_class_recall'] = dict(zip(labels_str, per_class_recall.compute().tolist()))
        metrics['confusion_matrix'] = c_matrix.compute().tolist()
        
        return metrics
    
def train_and_eval(model, optimizer, train_loader, val_loader, criterion, device, run_dir, labels_str = config.CLASS_NAMES, n_epochs = 20):
    best_val_macro_recall = float('-inf')
    history = defaultdict(list)
    metrics = {}
    metrics_and_history = {}
    for i in range(n_epochs):
        train_metrics = train_one_epoch(model, optimizer, train_loader, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device, labels_str=labels_str)
        history['epoch'].append(i+1)
        history['train_losses'].append(train_metrics['loss'])
        history['val_losses'].append(val_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_macro_f1'].append(val_metrics['macro_f1'])
        history['val_macro_recall'].append(val_metrics['macro_recall'])
        for c, r in val_metrics["per_class_recall"].items(): 
            history[f"recall_{c}"].append(r)
        
        if best_val_macro_recall < val_metrics['macro_recall']:
            best_val_macro_recall = val_metrics['macro_recall']
            metrics_and_history["best_val_cm"] = val_metrics['confusion_matrix']
            metrics_and_history["best_epoch"] = i + 1
            checkpoint_path = run_dir / 'best_model.pth'
            torch.save(model.state_dict(), checkpoint_path)
            print(f'Checkpoint saved: {checkpoint_path} | epoch = {i + 1}th')
            
        metrics[f'epoch_{i+1}_Cmatrix'] = val_metrics['confusion_matrix']
        
        
    metrics_and_history['metrics'] = metrics
    metrics_and_history['history'] = history
    
    return metrics_and_history
    
def fit(model, 
        optimizer, 
        train_loader, 
        criterion, 
        device, 
        run_dir, 
        val_loader = None, 
        labels_str = config.CLASS_NAMES, 
        *, 
        n_epochs: int, 
        ):
    """
    Train a model for a specified number of epochs.

    If val_loader is provided, evaluate after each epoch and save
    the checkpoint with the highest validation macro recall.

    If val_loader is None, train for the specified number of epochs
    and save the final checkpoint.

    The in-memory model retains the parameters from the last epoch.
    """
    best_val_macro_recall = float('-inf')
    history = defaultdict(list)
    metrics_and_history = {}
    if n_epochs < 1:
        raise ValueError("n_epochs must be positive")
    pbar = tqdm(range(n_epochs), desc="Training", unit="epoch")
    
    for i in pbar:
        train_metrics = train_one_epoch(model, optimizer, train_loader, criterion, device)
        history['epoch'].append(i+1)
        history['train_losses'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, criterion, device, labels_str=labels_str)
            history['val_losses'].append(val_metrics['loss'])
            history['val_macro_f1'].append(val_metrics['macro_f1'])
            history['val_macro_recall'].append(val_metrics['macro_recall'])
            for c, r in val_metrics["per_class_recall"].items(): 
                history[f"recall_{c}"].append(r)
            if best_val_macro_recall < val_metrics['macro_recall']:
                    best_val_macro_recall = val_metrics['macro_recall']
                    metrics_and_history["best_val_cm"] = val_metrics['confusion_matrix']
                    metrics_and_history["best_epoch"] = i + 1
                    checkpoint_path = run_dir / 'best_model.pth'
                    torch.save(model.state_dict(), checkpoint_path)
                    metrics_and_history['checkpoint_path'] = str(checkpoint_path)
    metrics_and_history['best_val_macro_recall'] = best_val_macro_recall if val_loader is not None else None        
    if val_loader is None:
        checkpoint_path = run_dir / 'final_model.pth'
        torch.save(model.state_dict(), checkpoint_path)
        best_val_macro_recall = None
        metrics_and_history["best_val_cm"] = None
        metrics_and_history["best_epoch"] = None
        metrics_and_history['checkpoint_path'] = str(checkpoint_path)
        print(f'Checkpoint saved: {checkpoint_path} at last epoch = {n_epochs}th')
    metrics_and_history['history'] = history
    return metrics_and_history
    
    
    

def train_and_test(model, optimizer, train_loader, test_loader, criterion, device, run_dir, labels_str = config.CLASS_NAMES, n_epochs = 20):
    
    history = defaultdict(list)
    test_metrics = {}
    metrics_and_history = {}
    for i in range(n_epochs):
        train_metrics = train_one_epoch(model, optimizer, train_loader, criterion, device)
        
        history['epoch'].append(i+1)
        history['train_losses'].append(train_metrics['loss'])
        
        history['train_acc'].append(train_metrics['accuracy'])
        
    checkpoint_path = run_dir / 'final_model.pth'
    torch.save(model.state_dict(), checkpoint_path)
    print(f'Checkpoint saved: {checkpoint_path} | epoch = {i + 1}th')
    
    test_metric = evaluate(model, test_loader, criterion, device, labels_str=labels_str)
    test_metrics['test_macro_f1'] = test_metric['macro_f1']
    test_metrics['test_macro_recall'] = test_metric['macro_recall']
    test_metrics['test_accuracy'] = test_metric['accuracy']
    test_metrics['test_cm'] = test_metric['confusion_matrix']
    for c, r in test_metric["per_class_recall"].items(): 
        test_metrics[f"recall_{c}"] = r
    
    metrics_and_history['test_metrics'] = test_metrics
    metrics_and_history['history'] = history
    
    return metrics_and_history