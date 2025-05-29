import unittest
import numpy as np
import rasterio
from rasterio.transform import from_origin
import os
from pytRIBS.land.land import LandProcessor # Adjust import if necessary

class TestLandProcessor(unittest.TestCase):

    def setUp(self):
        # Create dummy raster files for testing
        self.classified_raster_path = "dummy_classified.tif"
        self.mask_path = "dummy_mask.tif"
        self.output_raster_path = "dummy_output.tif"
        self.new_class_id = 5
        self.mask_value = 1 # Value in mask that indicates change

        # Define raster properties
        self.width = 10
        self.height = 10
        self.transform = from_origin(0, self.height, 1, 1) # 1-meter resolution
        self.crs = "EPSG:32610" # Example CRS

        # Create dummy classified raster data (e.g., all class 1)
        self.classified_data = np.ones((self.height, self.width), dtype=np.uint8)
        # Create a small area to change in the original data
        self.classified_data[3:6, 3:6] = 2 

        with rasterio.open(
            self.classified_raster_path, 'w',
            driver='GTiff', height=self.height, width=self.width,
            count=1, dtype=self.classified_data.dtype,
            crs=self.crs, transform=self.transform
        ) as dst:
            dst.write(self.classified_data, 1)

        # Create dummy mask data (e.g., change a 3x3 square)
        self.mask_data = np.zeros((self.height, self.width), dtype=np.uint8)
        self.mask_data[3:6, 3:6] = self.mask_value # This area should be updated

        with rasterio.open(
            self.mask_path, 'w',
            driver='GTiff', height=self.height, width=self.width,
            count=1, dtype=self.mask_data.dtype,
            crs=self.crs, transform=self.transform # Ensure mask has same geo-referencing
        ) as dst:
            dst.write(self.mask_data, 1)

    def tearDown(self):
        # Clean up dummy files
        for f_path in [self.classified_raster_path, self.mask_path, self.output_raster_path]:
            if os.path.exists(f_path):
                os.remove(f_path)

    def test_update_land_from_mask(self):
        # processor = LandProcessor() # Instantiate if needed, or call static method directly
        updated_raster_array = LandProcessor.update_land_from_mask(
            self.classified_raster_path,
            self.mask_path,
            self.new_class_id,
            self.output_raster_path,
            mask_value=self.mask_value
        )

        # 1. Check if output file was created
        self.assertTrue(os.path.exists(self.output_raster_path))

        # 2. Read the output raster
        with rasterio.open(self.output_raster_path) as src:
            output_data = src.read(1)

        # 3. Verify returned array is same as read data
        np.testing.assert_array_equal(updated_raster_array, output_data, 
                                      err_msg="Returned array does not match data in output file.")

        # 4. Verify the shape of the output
        self.assertEqual(output_data.shape, self.classified_data.shape,
                         "Output raster shape mismatch.")

        # 5. Verify the changed areas
        expected_data = self.classified_data.copy()
        expected_data[self.mask_data == self.mask_value] = self.new_class_id
        
        np.testing.assert_array_equal(output_data, expected_data,
                                      err_msg="Raster data not updated correctly.")

if __name__ == '__main__':
    unittest.main()
