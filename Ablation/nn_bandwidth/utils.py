import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
from sklearn.neighbors import kneighbors_graph

def ECMMD(Z, Y, X, neighbors: int, kernel, sigma: float = 1.0) -> float:

    """
    Computes the Expected Conditional Maximum Mean Discrepancy (ECMMD) between two sets of samples.

    Parameters:
    - Z (torch.tensor): A nxd1 tensor representing the first set of samples. Each row corresponds to a sample.
    - Y (torch.tensor): A nxd1 tensor representing the second set of samples. Each row corresponds to a sample.
    - X (torch.tensor): A nxd2 array representing the set of samples from the conditioning distribution. Each row corresponds to a sample.
    - neighbors (int): The number of nearest neighbors to consider for computing the neighbors matrix.
    - kernel (function): A function that computes the kernel between two sets of samples Y and Z.
    - sigma (float): Bandwidth for Gaussian/Laplace kernel.

    Returns:
    - float: The computed ECMMD value.
    """
    # Size of batch
    batch = X.shape[0]

    # Compute neighbors matrix using sklearn
    # N_X = knn(X.numpy(), neighbors).toarray()
    N_X = kneighbors_graph(X.numpy(), neighbors, include_self=False).toarray()
    N_X = torch.tensor(N_X, dtype=torch.float32)  # Convert back to PyTorch tensor
    
    # Compute kernel matrices
    kernel_ZZ = kernel(Z, Z, sigma = sigma)
    kernel_YY = kernel(Y, Y, sigma = sigma)
    kernel_ZY = kernel(Z, Y, sigma = sigma)
    kernel_YZ = kernel(Y, Z, sigma = sigma)

    # Compute H matrix
    H = kernel_ZZ + kernel_YY - kernel_ZY - kernel_YZ

    # Compute ECMMD
    return torch.sum(H * N_X) / (batch * neighbors)

def datagenerate(simulation_setting: str, data_X):

    if simulation_setting == "Setting 1":

        g_X = torch.stack([torch.square(X[0]) + torch.exp((X[1] + X[2])/3) + torch.sin(X[3]*X[4]) for X in data_X])
        data_Y = torch.stack([t + torch.randn(1) for t in g_X])

    elif simulation_setting == "Setting 2":

        data_Y = torch.stack([torch.square(X[0]) + torch.exp(X[1] + X[2]/3) + X[3] - X[4] 
                             + 0.5 * (1 + torch.square(X[1]) + torch.square(X[4])) * torch.randn(1) for X in data_X])
        
    elif simulation_setting == "Setting 3":

        data_Y = torch.stack([(5 + torch.square(X[0])/3 + X[1]/2 + X[2]/2 + X[3] + X[4])
                             * torch.exp(.5 * ((torch.randn(1)-2) if (torch.rand(1) < 0.5) else (torch.randn(1)+2)))
                             for X in data_X])
        
    elif simulation_setting == "Setting 4":

        data_Y = torch.stack([((.25 * torch.randn(1) - X) if (torch.rand(1) < 0.5) else (.25 * torch.randn(1) + X))
                             for X in data_X])
        
    elif simulation_setting == "Setting 5":

        g_X = torch.stack([(torch.tensor(1) + X[0] + 0.5*X[1]) for X in data_X])
        data_Y = torch.stack([((t +  torch.randn(1)) if (torch.rand(1) < (2/3)) else - (t +  0.5 * torch.randn(1)))
                             for t in g_X])
        
    elif simulation_setting == "Setting 6":

        data_Y = torch.stack([(5 + (torch.square(X[0]) + torch.square(X[1]) + torch.square(X[2]))/3 + X[3] + X[4])
                                 * torch.exp(.5 * ((torch.randn(1)-2) if (torch.rand(1) < 0.5) else (torch.randn(1)+2)))
                                 for X in data_X])
        
    return data_Y

def conditional_mean(simulation_setting: str, data_X):

    if simulation_setting == "Setting 1":

        g_X = torch.stack([torch.square(X[0]) + torch.exp((X[1] + X[2])/3) + torch.sin(X[3]*X[4]) for X in data_X])
        mean_Y = g_X

    elif simulation_setting == "Setting 2":

        mean_Y = torch.stack([torch.square(X[0]) + torch.exp(X[1] + X[2]/3) + X[3] - X[4] for X in data_X])
        
    elif simulation_setting == "Setting 3":

        mean_Y = torch.stack([(5 + torch.square(X[0])/3 + X[1]/2 + X[2]/2 + X[3] + X[4])
                             * 0.5 * (torch.exp(torch.tensor(1 + 1/8)) + torch.exp(torch.tensor(-1 + 1/8))) for X in data_X])
        
    elif simulation_setting == "Setting 4":

        mean_Y = torch.zeros(len(data_X), 1)
        
    elif simulation_setting == "Setting 5":

        g_X = torch.stack([(torch.tensor(1) + X[0] + 0.5*X[1]) for X in data_X])
        mean_Y = torch.stack([(1/3) * t for t in g_X])
        
    elif simulation_setting == "Setting 6":

        mean_Y = torch.stack([(5 + (torch.square(X[0]) + torch.square(X[1]) + torch.square(X[2]))/3 + X[3] + X[4])
                             * 0.5 * (torch.exp(torch.tensor(1 + 1/8)) + torch.exp(torch.tensor(-1 + 1/8)))
                             for X in data_X])
        
    return mean_Y

def conditional_sd(simulation_setting: str, data_X):

    if simulation_setting == "Setting 1":

        sd_Y = torch.ones(len(data_X), 1)

    elif simulation_setting == "Setting 2":

        sd_Y = torch.stack([0.5 * (1 + torch.square(X[1]) + torch.square(X[4])) for X in data_X])
        
    elif simulation_setting == "Setting 3":

        g_X = torch.stack([(5 + torch.square(X[0])/3 + X[1]/2 + X[2]/2 + X[3] + X[4]) 
                              for X in data_X])
        var_Y = torch.stack([torch.square(t) 
                            * (0.5 * (torch.exp(torch.tensor(-2 + 0.25)) + torch.exp(torch.tensor(2 + 0.25)))
                            - torch.square(0.5 * (torch.exp(torch.tensor(1 + 1/8)) + torch.exp(torch.tensor(-1 + 1/8))))) 
                            for t in g_X])
        sd_Y = torch.stack([torch.sqrt(conditional_variance) for conditional_variance in var_Y])
        
    elif simulation_setting == "Setting 4":

        sd_Y = torch.stack([torch.sqrt(torch.square(X) + 0.25 ** 2) for X in data_X])
        
    elif simulation_setting == "Setting 5":

        g_X = torch.stack([(torch.tensor(1) + X[0] + 0.5*X[1]) for X in data_X])
        sd_Y = torch.stack([torch.sqrt((8/9) * (t ** 2) + torch.tensor(9/12)) for t in g_X])
        
    elif simulation_setting == "Setting 6":

        g_X = torch.stack([(5 + (torch.square(X[0]) + torch.square(X[1]) + torch.square(X[2]))/3 + X[3] + X[4]) 
                              for X in data_X])
        var_Y = torch.stack([torch.square(t) 
                                * (0.5 * (torch.exp(torch.tensor(-2 + 0.25)) + torch.exp(torch.tensor(2 + 0.25)))
                                - torch.square(0.5 * (torch.exp(torch.tensor(1 + 1/8)) + torch.exp(torch.tensor(-1 + 1/8))))) 
                                for t in g_X])
        sd_Y = torch.stack([torch.sqrt(conditional_variance) for conditional_variance in var_Y])
        
    return sd_Y

def conditional_quantile(simulation_setting: str, data_X, 
                         quantiles = None, n_sample_cond_quantiles: int = 5000):

    if quantiles == None:
        quantiles = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])

    standard_gaussian = torch.distributions.Normal(loc=0.0, scale=1.0)
    quantile_values_gaussian = standard_gaussian.icdf(quantiles)

    if simulation_setting == "Setting 1":

        g_X = torch.stack([torch.square(X[0]) + torch.exp((X[1] + X[2])/3) + torch.sin(X[3]*X[4]) for X in data_X])
        quantile_Y = quantile_values_gaussian + g_X.view(-1,1)

    elif simulation_setting == "Setting 2":

        mean_Y = torch.stack([torch.square(X[0]) + torch.exp(X[1] + X[2]/3) + X[3] - X[4] for X in data_X])
        sd_Y = torch.stack([0.5 * (1 + torch.square(X[1]) + torch.square(X[4])) for X in data_X])
        quantile_Y = quantile_values_gaussian * sd_Y.view(-1,1) + mean_Y.view(-1,1)

    elif simulation_setting == "Setting 3":

        random_normal = torch.randn(data_X.size(0), n_sample_cond_quantiles)
        random_bernoulli = torch.rand(data_X.size(0), n_sample_cond_quantiles) < 0.5

        noise = random_normal + (4 * random_bernoulli.float() - 2)

        base_term = (
            5 + data_X[:, 0:1]**2 / 3
            + data_X[:, 1:2] / 2
            + data_X[:, 2:3] / 2
            + data_X[:, 3:4]
            + data_X[:, 4:5]
        )
        data_Y = base_term * torch.exp(0.5 * noise)

        quantile_Y = torch.quantile(data_Y, quantiles, dim=1).T

    elif simulation_setting == "Setting 4":

        random_normal = 0.25 * torch.randn(data_X.size(0), n_sample_cond_quantiles)
        random_bernoulli = torch.rand(data_X.size(0), n_sample_cond_quantiles) < 0.5

        data_Y = torch.where(
            random_bernoulli, 
            - data_X,
            data_X
        ) + random_normal

        quantile_Y = torch.quantile(data_Y, quantiles, dim=1).T

    elif simulation_setting == "Setting 5":

        g_X = 1 + data_X[:, 0] + 0.5 * data_X[:, 1]

        random_normal = torch.randn(g_X.size(0), n_sample_cond_quantiles)
        random_bernoulli = torch.rand(g_X.size(0), n_sample_cond_quantiles) < (2 / 3)

        t = g_X.unsqueeze(1)
        data_Y = torch.where(
            random_bernoulli,
            t + random_normal,
            -(t + 0.5 * random_normal)
        )

        quantile_Y = torch.quantile(data_Y, quantiles, dim=1).T

    elif simulation_setting == "Setting 6":

        random_normal = torch.randn(data_X.size(0), n_sample_cond_quantiles)
        random_bernoulli = torch.rand(data_X.size(0), n_sample_cond_quantiles) < 0.5

        noise = torch.where(
            random_bernoulli,
            random_normal - 2,
            random_normal + 2
        )

        base_term = (
            5
            + (data_X[:, 0:1]**2 + data_X[:, 1:2]**2 + data_X[:, 2:3]**2) / 3
            + data_X[:, 3:4]
            + data_X[:, 4:5]
        )

        data_Y = base_term * torch.exp(0.5 * noise)

        quantile_Y = torch.quantile(data_Y, quantiles, dim=1).T

    return quantile_Y

def conditional_mean_sd_quantile_MSE(model, simulation_setting: str,
                                     data_X, eta_dimension,
                                     n_test_sample: int, n_mse_iterations: int, n_sample_eta: int = 10000,
                                     quantiles = None, n_sample_cond_quantiles: int = 5000):

    from utils import conditional_mean

    if quantiles == None:
        quantiles = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])

    mean_Y_given_X = conditional_mean(simulation_setting = simulation_setting, data_X = data_X)
    sd_Y_given_X = conditional_sd(simulation_setting = simulation_setting, data_X = data_X)
    quantiles_Y_given_X = conditional_quantile(simulation_setting = simulation_setting, data_X = data_X, quantiles = quantiles,
                                               n_sample_cond_quantiles = n_sample_cond_quantiles)

    MSE_conditional_mean = [None] * n_mse_iterations
    MSE_conditional_sd = [None] * n_mse_iterations
    MSE_conditional_quantiles = [None] * n_mse_iterations

    with torch.inference_mode():

        for iteration in tqdm(range(n_mse_iterations), desc="MSE iterations:"):

            MSE_conditional_mean_iter = 0
            MSE_conditional_sd_iter = 0
            MSE_conditional_quantiles_iter = 0 * quantiles

            for i in range(n_test_sample):

                X_current = data_X[(n_test_sample * iteration + i)]
                mean_Y_given_X_current = mean_Y_given_X[(n_test_sample * iteration + i)]
                sd_Y_given_X_current = sd_Y_given_X[(n_test_sample * iteration + i)]
                quantiles_Y_given_X_current = quantiles_Y_given_X[(n_test_sample * iteration + i)]

                eta_samples = torch.randn(n_sample_eta, eta_dimension)
                X_test = X_current.expand(n_sample_eta, -1) 
                input_test = torch.cat((X_test, eta_samples), dim=1) 

                samples_from_model = model(input_test)

                est_mean_Y_given_X_current = torch.mean(samples_from_model)
                est_sd_Y_given_X_current = torch.std(samples_from_model)
                est_quantiles_Y_given_X_current = torch.quantile(samples_from_model, quantiles)

                MSE_conditional_mean_iter += torch.square(mean_Y_given_X_current - est_mean_Y_given_X_current).item()
                MSE_conditional_sd_iter += torch.square(sd_Y_given_X_current - est_sd_Y_given_X_current).item()
                MSE_conditional_quantiles_iter += torch.square(quantiles_Y_given_X_current - est_quantiles_Y_given_X_current)
            
            MSE_conditional_mean[iteration] = MSE_conditional_mean_iter/n_test_sample
            MSE_conditional_sd[iteration] = MSE_conditional_sd_iter/n_test_sample
            MSE_conditional_quantiles[iteration] = (MSE_conditional_quantiles_iter.numpy())/n_test_sample
    
    MSE_conditional_mean = np.array(MSE_conditional_mean)
    MSE_conditional_sd = np.array(MSE_conditional_sd)
    MSE_conditional_quantiles = np.array(MSE_conditional_quantiles)

    mean_MSE_conditional_quantiles = np.mean(MSE_conditional_quantiles, axis=0)
    sd_MSE_conditional_quantiles = np.std(MSE_conditional_quantiles, axis = 0)

    mean_MSE = [
        np.mean(MSE_conditional_mean), 
        np.mean(MSE_conditional_sd), 
        *mean_MSE_conditional_quantiles
    ]

    sd_MSE = [
        np.std(MSE_conditional_mean), 
        np.std(MSE_conditional_sd), 
        *sd_MSE_conditional_quantiles
    ]/np.sqrt(n_mse_iterations)

    return (np.vstack([mean_MSE, sd_MSE]))

def train_model(initial_model, 
                n_samp_train, X_dimension, data_X, data_Y, 
                eta_dimension, 
                n_samp_validation, validation_data_X, validation_data_Y, 
                kernel, kernel_bandwidth, num_neighbors, 
                batch_size, optimizer, epochs: int = 1000, checkpoint_interval: int = 500, 
                lr_scheduler_indicator = True, lr_scheduler_step_size = 500, lr_scheduler_gamma = 0.1):
    
    from utils import ECMMD

    model = initial_model

    if lr_scheduler_indicator == True:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_scheduler_step_size, gamma=lr_scheduler_gamma)

    for epoch in range(epochs):

        train_eta = torch.randn(n_samp_train, eta_dimension)

        validation_eta = torch.randn(n_samp_validation, eta_dimension)

        # input data with concatenation along column
        train_input_data = torch.cat((data_X, train_eta), dim = 1)

        # input data with concatenation along column
        validation_input_data = torch.cat((validation_data_X, validation_eta), dim = 1)

        # Create a dataset and data loader
        dataset = TensorDataset(train_input_data, data_Y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        for batch_X_eta, batch_Y in dataloader:
            # Forward pass
            Z = model(batch_X_eta)
            loss = (ECMMD(Z, batch_Y, batch_X_eta[:, :X_dimension], kernel=kernel, neighbors=num_neighbors, sigma=kernel_bandwidth))**2
            
            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Update learning rate
        if lr_scheduler_indicator == True:
            scheduler.step()

            if (epoch + 1) % lr_scheduler_step_size == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Learning Rate Reduced to: {scheduler.get_last_lr()[0]}")


        # Validation loss computation
        model.eval()
        with torch.inference_mode():
            Z_val = model(validation_input_data)
            validation_loss = (ECMMD(Z_val, validation_data_Y, validation_input_data[:, :X_dimension], kernel=kernel, neighbors=num_neighbors, sigma=kernel_bandwidth))**2
        
        # Print progress at intervals
        if (epoch + 1) % checkpoint_interval == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Validation Loss: {validation_loss.item()}")

    
    return model


def experiment(simulation_setting: str,
               initial_model,
               n_samp_train: int, n_samp_test: int, n_samp_validation: int,
               n_iter_test: int,
               X_dimension: int, eta_dimension: int,
               kernel, kernel_bandwidth, num_neighbors: int, 
               batch_size: int, epochs: int = 1000, learning_rate: float = 1e-4, 
               lr_scheduler_indicator = True, lr_scheduler_step_size = 500, lr_scheduler_gamma = 0.1,
               weight_decay_indicator = False, weight_decay = 1e-4,
               checkpoint_interval: int = 500):
    
    from utils import datagenerate, train_model, conditional_mean_sd_quantile_MSE

    model = initial_model
    
    data_X = torch.randn(n_samp_train, X_dimension)
    data_Y = datagenerate(simulation_setting = simulation_setting, data_X = data_X)

    validation_data_X = torch.randn(n_samp_validation, X_dimension)
    validation_data_Y = datagenerate(simulation_setting = simulation_setting, data_X = validation_data_X)

    if weight_decay_indicator == True:
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay = weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

    model = train_model(initial_model = model, 
                        n_samp_train = n_samp_train, X_dimension = X_dimension, data_X = data_X, data_Y = data_Y, 
                        eta_dimension = eta_dimension,
                        n_samp_validation = n_samp_validation, validation_data_X = validation_data_X, validation_data_Y  =validation_data_Y, 
                        kernel = kernel, kernel_bandwidth = kernel_bandwidth, num_neighbors = num_neighbors, 
                        batch_size = batch_size, optimizer = optimizer, epochs = epochs, checkpoint_interval = checkpoint_interval, 
                        lr_scheduler_indicator = lr_scheduler_indicator, lr_scheduler_step_size = lr_scheduler_step_size, lr_scheduler_gamma = lr_scheduler_gamma)
    
    data_X_MSE = torch.randn(n_samp_test * n_iter_test, X_dimension)

    MSE_result = conditional_mean_sd_quantile_MSE(model = model, simulation_setting = simulation_setting,
                                                  data_X = data_X_MSE, eta_dimension = eta_dimension,
                                                  n_test_sample = n_samp_test, n_mse_iterations = n_iter_test)
    
    return(MSE_result)


