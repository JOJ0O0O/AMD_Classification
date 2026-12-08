n_folds = 2 #Number of folds

#Choose which size the images get resized to
image_size = (64, 64)

#Parameter Grid configuration
param_grid = {
        'module__channels': [(32, 64),(32, 64, 128), (64, 128, 256)],
        'module__kernel_size': [3],
        'lr': [0.001],
        'max_epochs': [5],
        'optimizer__weight_decay': [0.0],
        'batch_size': [64],
        'module__hidden_features' : [128, 256]
    }

#Parameter Grid configuration for the logistic regression
"""logreg_param_grid = param_grid.copy()
logreg_param_grid.__delitem__('module__channels')
logreg_param_grid.__delitem__('module__kernel_size')
logreg_param_grid['lr'] = [1e-4, 1e-3]
logreg_param_grid['max_epochs'] = [5, 10, 20, 50]
logreg_param_grid['optimizer__weight_decay'] = [0.0, 1e-4, 1e-2]
logreg_param_grid.__delitem__('module__hidden_features')"""


logreg_param_grid = param_grid.copy()
logreg_param_grid.__delitem__('module__channels')
logreg_param_grid.__delitem__('module__kernel_size')
logreg_param_grid['lr'] = [1e-3]
logreg_param_grid['max_epochs'] = [50, 100, 200]
logreg_param_grid['optimizer__weight_decay'] = [1e-2]
logreg_param_grid.__delitem__('module__hidden_features')