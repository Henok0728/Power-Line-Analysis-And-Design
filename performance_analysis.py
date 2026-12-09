from abc import ABC
import numpy as np
import cmath
import math


class TransmissionLine(ABC):
    def __init__(self, distance, impedance, admittance):
        self.distance = distance
        self.impedance = impedance
        self.admittance = admittance
    @abstractmethod
    def voltage_regulation(self):
        pass
    @abstractmethod
    def efficiency(self):   
        pass
    @abstractmethod
    def parameters(self):
        pass
class ShortTransmissionLine(TransmissionLine):
    def __init__(self, distance, impedance):
        super().__init__(distance, impedance, 0)
    def parameters(self):
        if self.distance>=80:
                return f" Not applicable"
        result = np.array([[0,0],[self.impedance,0]])
        return result
    def voltage_regulation(self,sending_voltage,load_current):
        if self.distance>=80:
                return f" Not applicable"
        receiving_voltage = sending_voltage - self.impedance * load_current
        voltage_regulation = (abs(sending_voltage) - abs(receiving_voltage)) / abs(receiving_voltage) * 100
        return voltage_regulation
        
    def efficiency(self,sending_voltage,load_current,load_power):
        if self.distance>=80:
                return f" Not applicable"
        receiving_voltage = sending_voltage - self.impedance * load_current
        sending_power = abs(sending_voltage * load_current)
        efficiency = (load_power / sending_power) * 100
        return efficiency
class mediumTransmissionLine(TransmissionLine):
    def __init__(self, distance, impedance, admittance):
        super().__init__(distance, impedance, admittance)
    def parameters(self):
        if self.distance<80 or self.distance>=240:
                return f" Not applicable"
        a= 1 + math.round(self.impedance * self.admittance,4)/2
        b= self.impedance
        c=self.admittance * (1 + math.round(self.impedance * self.admittance,4)/4)
        d= 1 + math.round(self.impedance * self.admittance,4)/2
        result=np.array([[a,b],[c,d]])
        return result
    def voltage_regulation(self,sending_voltage,load_current):
        if self.distance<80 or self.distance>=240:
                return f" Not applicable"
        receiving_voltage = sending_voltage - (self.impedance + (self.admittance * self.impedance**2)/2) * load_current
        voltage_regulation = (abs(sending_voltage) - abs(receiving_voltage)) / abs(receiving_voltage) * 100
        return voltage_regulation
        
    def efficiency(self,sending_voltage,load_current,load_power):
        if self.distance<80 or self.distance>=240:
                return f" Not applicable"
        receiving_voltage = sending_voltage - (self.impedance + (self.admittance * self.impedance**2)/2) * load_current
        sending_power = abs(sending_voltage * load_current)
        efficiency = (load_power / sending_power) * 100
        return efficiency
class LongTransmissionLine(TransmissionLine):
    def __init__(self, distance, impedance, admittance):
        super().__init__(distance, impedance, admittance)
    def parameters(self):
        if self.distance<240:
                return f" Not applicable"
        a= math.cosh(math.sqrt(self.impedance * self.admittance) * self.distance)
        b= self.impedance * math.sinh(math.sqrt(self.impedance * self.admittance) * self.distance)/math.sqrt(self.impedance * self.admittance)
        c= self.admittance * math.sinh(math.sqrt(self.impedance * self.admittance) * self.distance)/math.sqrt(self.impedance * self.admittance)
        d= math.cosh(math.sqrt(self.impedance * self.admittance) * self.distance)
        result=np.array([[a,b],[c,d]])
        return result
    def voltage_regulation(self,sending_voltage,load_current):
        if self.distance<240:
                return f" Not applicable"
        receiving_voltage = sending_voltage - (self.impedance + (self.admittance * self.impedance**2)/2) * load_current
        voltage_regulation = (abs(sending_voltage) - abs(receiving_voltage)) / abs(receiving_voltage) * 100
        return voltage_regulation
        
    def efficiency(self,sending_voltage,load_current,load_power):
        if self.distance<240:
                return f" Not applicable"
        receiving_voltage = sending_voltage - (self.impedance + (self.admittance * self.impedance**2)/2) * load_current
        sending_power = abs(sending_voltage * load_current)
        efficiency = (load_power / sending_power) * 100
        return efficiency
        