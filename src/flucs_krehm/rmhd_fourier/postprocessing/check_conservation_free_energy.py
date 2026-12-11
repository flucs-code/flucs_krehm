from runpy import run_module

if __name__ == "__main__":
    run_module(
        "flucs_krehm.krehm_fourier.postprocessing.check_conservation_free_energy",
        run_name="__main__",
        alter_sys=True,
    )
