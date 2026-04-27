from sklearn.base       import BaseEstimator, TransformerMixin
import numpy            as np

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.income_means_ = {}

    def fit(self, X, y=None):
        self.income_means_ = X.groupby('JobLevel')['MonthlyIncome'].mean().to_dict()
        return self

    def transform(self, X):
        """Crea varaibles extras en el DataFrame

        Args:
            X (_type_): Data

        Returns:
            X_Copy: Dataframe con las nuevas variables
        """

        X_copy = X.copy()

        X_copy['level_mean_income'] = X_copy['JobLevel'].map(self.income_means_)

        # Ratio de jefes
        X_copy['ratio_same_manager'] = (X_copy['YearsWithCurrManager'] / (X_copy['YearsAtCompany'] + 1)).replace([np.inf, -np.inf], 0).fillna(0)

        # Años en la empresa vs Edad
        X_copy['Tenure_Age_Ratio']      =   X_copy['YearsAtCompany'] / (X_copy['Age'] + 1)

        # Ratio salario por nivel
        X_copy['ratio_income_x_level'] = (X_copy['MonthlyIncome'] / X_copy['level_mean_income']).replace([np.inf, -np.inf], 0).fillna(0)

        # Income per Year (Aquí pusiste +1, lo cual previene el 0 en el denominador, ¡bien ahí!)
        X_copy['Income_per_Year'] = (X_copy['MonthlyIncome'] / (X_copy['TotalWorkingYears'] + 1)).replace([np.inf, -np.inf], 0).fillna(0)

        # Ratio años compañía (0/0 generará NaN si TotalWorkingYears es 0)
        X_copy['ratio_years_company'] = (X_copy['NumCompaniesWorked'] / (X_copy['TotalWorkingYears'] + 1)).replace([np.inf, -np.inf], 0).fillna(0)

        X_copy = X_copy.drop(columns=['level_mean_income'])

        return X_copy

