from astroquery.astrometry_net import AstrometryNet 
import pandas as pd

def validate_mission_report(csv_path, api_key): 
    # 1. Load the huge 24k+ list 
    df = pd.read_csv(csv_path)

    # 2. SORT and FILTER (Crucial step to avoid timeout)
    # We only need the top 200 brightest stars to solve the geometry.
    df_sorted = df.sort_values(by='Flux_Total', ascending=False)
    top_stars = df_sorted.head(20) 

    sources = list(zip(top_stars['X_SubPixel'], top_stars['Y_SubPixel']))

    # 3. Setup Solver with Scale Hints
    ast = AstrometryNet()
    ast.api_key = api_key

    print(f"Submitting top 20/24443 brightest sources for {csv_path}...")

    try:
        # scale_type='ev' (Estimated Value) helps the solver narrow its search
        # We assume a common 8k sensor scale, but you can adjust these bounds.
        wcs_header = ast.solve_from_source_list(df['X_SubPixel'], 
        df['Y_SubPixel'], 
        8192, 
        8192, 
        scale_units='arcsecperpix',
        scale_type='ul',          # 'ul' means Upper/Lower bounds
        scale_lower=0.1,          # Narrowest likely view
        scale_upper=2.0,          # Widest likely view
        parity=2,                 # 2 = Try both normal and mirrored (Safer)
        solve_timeout=300)
        
        if wcs_header:
            print("--- SUCCESS: MISSION VALIDATED ---")
            print("VALIDATION SUCCESS: The coordinates match the real sky!")
            print(f"Center RA: {wcs_header.get('CRVAL1')}")
            print(f"Center Dec: {wcs_header.get('CRVAL2')}")
        else:
            print("VALIDATION FAILED: Pattern not found in star catalogs.")
            print("Try increasing the top star count to 500.")

    except Exception as e:
        print(f"Validation Error: {e}")    

if __name__ == "__main__":
    validate_mission_report("MISSION_REPORT_hiptyc_2020_8k.csv", "kkhhcvdgielgusfl")