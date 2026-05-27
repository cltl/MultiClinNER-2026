from lightning.pytorch.cli import LightningCLI

from datamodules import NerDataModule
from models import NerModule

class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.link_arguments("data.batch_size",
                              "model.batch_size")
        parser.link_arguments("data.pretrained_model",
                              "model.pretrained_model")

def cli_main():
    cli = MyLightningCLI(NerModule, NerDataModule, save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    cli_main()
