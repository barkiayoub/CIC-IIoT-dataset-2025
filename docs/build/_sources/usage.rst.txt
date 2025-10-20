Usage Guide
===========

Basic Usage
-----------

1. Install dependencies:

.. code-block:: bash

   pip install lazypredict category_encoders joblib pandas numpy matplotlib seaborn scikit-learn

2. Run the pipeline:

.. code-block:: python

   from mixed_data_ml_pipeline import main
   main()

Configuration
-------------

Update the following variables in the script:

* ``target_column = 'your_target_column'``
* File path in ``load_and_explore_data()``

Advanced Features
-----------------

Model Comparison
~~~~~~~~~~~~~~~~

.. code-block:: python

   from mixed_data_ml_pipeline import run_lazypredict_comparison
   models_df, execution_time = run_lazypredict_comparison(X, y_encoded, preprocessor, 'classification')

Pipeline Persistence
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from mixed_data_ml_pipeline import save_pipeline, load_and_test_pipeline
   
   # Save
   save_pipeline(model, preprocessor, label_encoder, X, numeric_features, categorical_features, model_type, target_column, data.shape, training_time)
   
   # Load
   pipeline = load_and_test_pipeline('mixed_data_ml_pipeline.pkl')
