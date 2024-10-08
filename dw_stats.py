
from DW_Model.dw_measurement import DW_Measurement

class DW_Stats:
    """
    DW_Stats is a class that represents statistics over several measurements with digital wolfram

    Attributes:
        measurements: list of DW_Measurement objects
        ocal_list : list of calibration values
        .... others?

    Methods:
        print(): prints all attributes of the class (for debug purpose)

    Usage:
        new_measurement = DW_Measurement()
    """
    
    def __init__(self):
        self.nr_of_measurements = 0
        self.measurement = []
        self.ocal_list = []
        
    def print(self):
        
        print("Number of measurements: ", self.nr_of_measurements)
        
    def createNewMeasurement(self):
        self.measurement.append(DW_Measurement())
        self.nr_of_measurements = 0;
        
    def writeStatsToFile(self):
        pass
    
    def reset(self):
        self.nr_of_measurements = 0
        self.measurement = []
        #self.ocal_list = []
        
    def addOcal(self,ocal):
        self.ocal_list.append(ocal)
        