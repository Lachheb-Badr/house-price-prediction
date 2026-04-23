from pydantic import BaseModel
from typing import Optional

class HouseFeatures(BaseModel):
    bedrooms: int
    bathrooms: float
    sqft_living: int
    sqft_lot: int
    floors: float
    waterfront: int
    view: int
    condition: int
    grade: int
    sqft_above: int
    sqft_basement: int
    zipcode: int
    lat: float
    long: float
    month_sold: int
    is_renovated: int
    years_since_renovation: Optional[int] = None  
    house_age: int