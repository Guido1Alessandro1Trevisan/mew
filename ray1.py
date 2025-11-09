
import ray


@ray.remote
class LinearModel():

    def __init__(self, w0, w1):

        self.w0 = w0
        self.w1 = w1

    def convert(self, celsius):

        return celsius * self.w0 + self.w1
    
linear = LinearModel.remote(1.8, 32)

fahrenheit_ref = linear.convert.remote(100)

fahrenheit = ray.get(fahrenheit_ref)
print(f"{100} Celsius is {fahrenheit} fahrenheit")

