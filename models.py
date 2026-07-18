"""
This module defines the SQLAlchemy ORM models for the database tables used in the assignment.
It includes a base class for common attributes and two specific table models:
"""

from sqlalchemy import Column, Float, Integer, String
from sqlalchemy.orm import declarative_base

# Create a base class for all ORM models to inherit from
Base = declarative_base()


class BaseTable(Base):
    """
    A base class for common attributes shared across all table models.

    Provides common attributes and configurations for derived table models.

    Attributes:
        id (int):  The auto-incrementing primary key.
        X (float): The independent variable coordinate, required for all tables.
    """
    __abstract__ = True
    id = Column(Integer, primary_key=True, autoincrement=True)
    X = Column(Float, nullable=False)


class TrainingDataTable(BaseTable):
    """
    An ORM model representing the training data table.

    Inherits from BaseTable. Represents Table 1, storing the independent variable and target values for four different training datasets.

    Attributes:
        __tablename__ (str): The physical name of the table in the database.
        Y1 (float):          Target values for the first training dataset.
        Y2 (float):          Target values for the second training dataset.
        Y3 (float):          Target values for the third training dataset.
        Y4 (float):          Target values for the fourth training dataset.
    """
    __tablename__ = "training_data"
    Y1 = Column(Float, nullable=False)
    Y2 = Column(Float, nullable=False)
    Y3 = Column(Float, nullable=False)
    Y4 = Column(Float, nullable=False)


class TestDataMappingsTable(BaseTable):
    """
    An ORM model representing the test data mappings table.

    Inherits from BaseTable. Represents Table 2, storing the independent variable, actual Y-values, calculated deviations, and identifiers for matched ideal functions.

    Attributes:
        __tablename__ (str):    The physical name of the table in the database.
        Y (float):              The actual Y-value from the test dataset.
        Delta_Y (float):        The calculated absolute deviation from the ideal function.
        No_of_ideal_func (str): The column string identifier of the matched ideal function.
    """
    __tablename__ = "test_data_mappings"
    Y = Column(Float, nullable=False)
    Delta_Y = Column(Float, nullable=False)
    No_of_ideal_func = Column(String, nullable=False)
