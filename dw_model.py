
from DW_Model.dw_algo import DW_Algorithm
from DW_Model.dw_stats import DW_Stats


class DWModel:
    
    def __init__(self, config):
        self.mode = 0        # 0: normal, 1: orbital
        self.config = config
        self.dw_algorithm = DW_Algorithm()
        self.dw_stats = DW_Stats()         # DW_Stats contains a list of DW_Measurement objects
        
    def reset(self):
        self.dw_algorithm.reset()
        self.dw_stats.reset()
        
    def setMode(self, mode):
        self.mode = mode
        
    def startMeasurement(self):
        
        # reset the algorithm
        self.dw_algorithm.reset()
        
        # create new measurement object
        self.dw_stats.createNewMeasurement()
        
    def evaluateData(self,voltage_data,current_data):
        
        # get conditions for actual chunk
        condition_dict = self.dw_algorithm.run(voltage_data,current_data)
        
        # do statistics if needed?
        
        return condition_dict
    
    