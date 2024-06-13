

class DW_Measurement:
    """
    DW_Measurement is a class that represents one measurement with digital wolfram

    Attributes:
        mode: string, "normal" or "orbital"
        ASQ: Arc Start Time
        .... others?

    Methods:
        print(): prints all attributes of the class (for debug purpose)

    Usage:
        new_measurement = DW_Measurement()
    """
    
    def __init__(self, mode):
        self.mode = mode        # 0: normal, 1: orbital
        self.ASQ = 0
        
    
        