import random
from micrograd.engine import Value

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0
            
    def parameters(self):
        return []
    
class Neuron(Module):
    def __init__(self, nin, nonlin=True):
        '''
            Creating a neuron over here - assigning random weights and biases 
        '''
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]       # assigning random bias between -1,1
        self.b = Value(0)                             
        self.nonlin = nonlin

    def __call__(self, x):
        '''
            This method will be call when in the layer the __call__ will be called - because it has instances of the neuron 
            over here the calculations multiplication of weights and input happen, and the activation function is applied
        '''
        act = sum((xi*wi for wi, xi in zip(self.w, x)), self.b)       
        return act.relu() if self.nonlin else act
    
    def parameters(self):
        return self.w + [self.b]
    
    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"

class Layer(Module):
    '''
        One layer with n number of neurons are stored here
    '''
    
    def __init__(self, nin, nout, **kwargs):
        '''
            Instances will be created of the neurons - one layer
        '''
        self.neuron = [Neuron(nin, **kwargs) for _ in range(nout)]     # nout is for the number of neurons to be created
        
    def __call__(self, x):
        '''
            This method will be called when the __call__ method in the MLP will be called 
            This returns the output of each neuron that will be multiplyed with the weights of the next neuron
        '''
        outs = [n(x) for n in self.neuron]
        return outs[0] if len(outs) == 1 else outs
    
    def parameters(self):
        return [p for neuron in self.neuron for p in neuron.parameters()]
    
    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neuron)}]"
    
class MLP(Module):
    def __init__(self,nin,nouts):
        '''
            Creating the layers will have all the layers of the complete neural network
        '''
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1], nonlin = i != len(nouts) - 1) for i in range(len(nouts))]
        
    def __call__(self, x):
        '''
            from here all the instances will be called the MLP will trigger the Layer 
        '''
        for layer in self.layers:     
            x = layer(x)            # the value of x keeps changing
        return x
    
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
    
    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"