from typing import Optional

import torch
import torch.nn as nn


class SpatialEmbedding2D(nn.Module):
    """Embedding layer for 2D spatial categorical data."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        """
        Args:
            num_embeddings: Number of unique categories (vocabulary size)
            embedding_dim: Dimension of the embedding vector for each category
        """
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Categorical input tensor of shape (B, H, W) with integer class
              indices

        Returns:
            Embedded tensor of shape (B, embedding_dim, H, W)
        """
        # x shape: (B, H, W)
        # Flatten spatial dimensions for embedding lookup
        B, H, W = x.shape
        x_flat = x.reshape(-1)  # (B*H*W,)

        # Embed
        # (B*H*W, embedding_dim)
        embedded = self.embedding(x_flat)

        # Reshape back to spatial
        # (B, H, W, embedding_dim)
        embedded = embedded.view(B, H, W, self.embedding_dim)

        # Permute to channel-first format
        # (B, embedding_dim, H, W)
        embedded = embedded.permute(0, 3, 1, 2)

        return embedded


class MultiCategoricalEmbedding2D(nn.Module):
    """Handle multiple categorical feature channels with separate embeddings."""

    def __init__(self, categorical_configs: dict[str, dict]):
        """
        Args:
            categorical_configs: Dict mapping feature names to their config
            Example:
                {'landfire_fuel': {'num_classes': 46, 'embedding_dim': 16}}
        """
        super().__init__()

        self.feature_names = list(categorical_configs.keys())
        self.embeddings = nn.ModuleList()
        self.embedding_dims = []

        for feature_name in self.feature_names:
            config = categorical_configs[feature_name]
            num_classes = config['num_classes']
            # Default to 16
            embedding_dim = config.get('embedding_dim', 16)

            self.embeddings.append(
                SpatialEmbedding2D(num_classes, embedding_dim)
            )
            self.embedding_dims.append(embedding_dim)

        self.total_embedding_dim = sum(self.embedding_dims)

    def forward(self, categorical_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            categorical_features: Tensor of shape (B, num_categorical, H, W)

        Returns:
            Embedded features of shape (B, total_embedding_dim, H, W)
        """
        if categorical_features.numel() == 0:
            return None

        B, C, H, W = categorical_features.shape

        embedded_features = []
        for i, embedding_layer in enumerate(self.embeddings):
            # Extract the i-th categorical channel
            cat_channel = categorical_features[:, i, :, :]  # (B, H, W)

            # Embed it
            # (B, embedding_dim, H, W)
            embedded = embedding_layer(cat_channel)
            embedded_features.append(embedded)

        # Concatenate all embedded features
        if embedded_features:
            # (B, total_embedding_dim, H, W)
            return torch.cat(embedded_features, dim=1)
        return None


class InitialConvBlock(nn.Module):
    """Initial convolutional block with residual connection.

    Main path: Conv2D → LeakyReLU → Dropout → Conv2D
    Skip path: Conv2D + Dropout
    """

    def __init__(self, in_channels, out_channels, dropout_rate=0.1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.leakyrelu = nn.LeakyReLU(inplace=False)
        self.dropout1 = nn.Dropout2d(dropout_rate)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

        # Skip connection
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1),
            nn.Dropout2d(dropout_rate),
        )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.leakyrelu(out)
        out = self.dropout1(out)
        out = self.conv2(out)

        out += identity
        return out


class ResidualBlock(nn.Module):
    """Residual block from Figure A-1.

    Main path: LeakyReLU → Dropout → (Maxpool/Conv2D) → LeakyReLU → Dropout → Conv2D → Dropout
    Skip path: Conv2D + Dropout (with stride matching encoder/decoder mode)
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        encoder=True,
        dropout_rate=0.1,
    ):
        super().__init__()
        self.encoder = encoder

        self.leakyrelu1 = nn.LeakyReLU(inplace=False)
        self.dropout1 = nn.Dropout2d(dropout_rate)

        # Encoder mode: MaxPool2d with stride=2 (downsampling)
        # Decoder mode: Conv2D with stride=1 (no downsampling)
        if encoder:
            self.spatial_layer = nn.MaxPool2d(kernel_size=2, stride=2)
        else:
            self.spatial_layer = nn.Conv2d(
                in_channels, in_channels, kernel_size=3, stride=1, padding=1
            )

        self.leakyrelu2 = nn.LeakyReLU(inplace=False)
        self.dropout2 = nn.Dropout2d(dropout_rate)

        # Determine conv2 input channels after pooling
        conv2_in_channels = in_channels

        self.conv2 = nn.Conv2d(
            conv2_in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.dropout3 = nn.Dropout2d(dropout_rate)

        # Skip connection - ALWAYS Conv2D + Dropout with stride matching encoder/decoder
        # Encoder: stride=2 to match MaxPool downsampling
        # Decoder: stride=1 (no downsampling)
        stride = 2 if encoder else 1
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
            nn.Dropout2d(dropout_rate),
        )

    def forward(self, x):
        # Skip path
        identity = self.shortcut(x)

        # Main path
        out = self.leakyrelu1(x)
        out = self.dropout1(out)

        out = self.spatial_layer(out)

        out = self.leakyrelu2(out)
        out = self.dropout2(out)
        out = self.conv2(out)
        out = self.dropout3(out)

        # Combine skip + main
        out += identity
        return out


class CNNAutoencoder(nn.Module):
    """CNN Autoencoder for wildfire spread prediction.

    Architecture from Figure A-1 in "Next Day Wildfire Spread" (Huot et al., 2022):

    1. Initial Conv Block (with residual)
    2. ResBlock (Maxpool) - encoder 1
    3. ResBlock (Maxpool) - encoder 2
    4. Upsample
    5. ResBlock (Conv2D) - decoder 1
    6. Upsample
    7. ResBlock (Conv2D) - decoder 2
    8. Final Conv2D output

    Key features:
    - 16 filters for most blocks, 32 for encoder 2
    - LeakyReLU activation throughout
    - Dropout rate of 0.1

    """

    def __init__(
        self,
        num_continuous_channels: int = 12,
        categorical_configs: Optional[dict[str, dict]] = None,
        out_channels: int = 1,
        dropout_rate: float = 0.1,
    ):
        """
        Args:
            num_continuous_channels: Number of continuous input feature channels
            categorical_configs: Dict mapping categorical feature names to
              configs
              Example:
               {'landfire_fuel_type': {'num_classes': 142, 'embedding_dim': 16}}
            out_channels: Number of output channels (must be 1 for current 
              multi-task setup!)
            dropout_rate: Dropout rate (default: 0.1)
        """
        super().__init__()

        # Validate out_channels for multi-task setup
        if out_channels != 1:
            raise ValueError(
                f"Multi-task model requires out_channels=1, got "
                f"{out_channels}. Each task outputs a single channel "
                f"independently."
            )

        self.num_continuous_channels = num_continuous_channels
        self.categorical_configs = categorical_configs or {}

        # Categorical embedding layer
        if self.categorical_configs:
            self.categorical_embeddings = MultiCategoricalEmbedding2D(
                categorical_configs
            )
            total_embedding_dim = (
                    self.categorical_embeddings.total_embedding_dim
            )
        else:
            self.categorical_embeddings = None
            total_embedding_dim = 0

        # Total input channels = continuous + embedded categorical
        total_in_channels = num_continuous_channels + total_embedding_dim

        print(f"Model architecture:")
        print(f"  Continuous channels: {num_continuous_channels}")
        print(f"  Categorical embedding dim: {total_embedding_dim}")
        print(f"  Total input channels: {total_in_channels}")

        # Initial convolutional block
        self.initial_block = InitialConvBlock(
            total_in_channels, 16, dropout_rate=dropout_rate
        )

        # Encoder - TWO ResBlocks with MaxPool downsampling
        self.encoder1 = ResidualBlock(16, 16, encoder=True,
                                      dropout_rate=dropout_rate)
        self.encoder2 = ResidualBlock(16, 32, encoder=True,
                                      dropout_rate=dropout_rate)

        # Decoder - with separate upsampling
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.decoder1 = ResidualBlock(32, 32, encoder=False,
                                      dropout_rate=dropout_rate)

        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.decoder2 = ResidualBlock(32, 16, encoder=False,
                                      dropout_rate=dropout_rate)

        # Final output convolution
        self.conv_final_polygon = nn.Conv2d(16, out_channels, kernel_size=1,
                                            stride=1)
        self.pm25_head = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=False),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=False),
            nn.Conv2d(32, out_channels, kernel_size=1),
        )

    def forward(
        self, features: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            features: Dict with 'continuous' and 'categorical' tensors
                     continuous: (B, C_cont, H, W)
                     categorical: (B, C_cat, H, W)

        Returns:
            A dictionary which holds a tensor of shape (B, out_channels, H, W)
            for each label.
        """
        continuous = features['continuous']
        categorical = features['categorical']

        # Embed categorical features
        if (categorical is not None and categorical.numel() > 0 and 
                self.categorical_embeddings is not None):
            embedded_categorical = self.categorical_embeddings(categorical)
            # Concatenate continuous and embedded categorical
            x = torch.cat([continuous, embedded_categorical], dim=1)
        else:
            x = continuous

        # Initial block
        x = self.initial_block(x)

        # Encoder - 2 pooling blocks
        x = self.encoder1(x)
        x = self.encoder2(x)

        # Decoder with separate upsampling
        x = self.upsample1(x)
        x = self.decoder1(x)

        x = self.upsample2(x)
        x = self.decoder2(x)

        # Final output
        polygon_output = self.conv_final_polygon(x)
        pm25_output = self.pm25_head(x)

        return {
            "polygon": polygon_output,
            "pm25": pm25_output,
        }


def create_model(
    num_continuous_channels: int = 12,
    categorical_configs: Optional[dict[str, dict]] = None,
    out_channels: int = 1,
    dropout_rate: float = 0.1
) -> CNNAutoencoder:
    """Factory function to create the CNN autoencoder model.

    Args:
        num_continuous_channels: Number of continuous input feature channels
        categorical_configs: Dict mapping categorical feature names to configs
        out_channels: Number of output channels
        dropout_rate: Dropout rate

    Returns:
        CNNAutoencoder model
    """
    return CNNAutoencoder(
        num_continuous_channels=num_continuous_channels,
        categorical_configs=categorical_configs,
        out_channels=out_channels,
        dropout_rate=dropout_rate
    )


if __name__ == "__main__":
    # Test the model

    # Example categorical configs
    categorical_configs = {
        "landfire_fuel": {
            "num_classes": 46,
            "embedding_dim": 16,
        }
    }

    model = create_model(
        num_continuous_channels=10,
        categorical_configs=categorical_configs,
        out_channels=1
    )

    # Print model summary
    print(model)
    print("\nModel parameters:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Test with dummy input
    batch_size = 4
    input_size = 256  # After random crop from 1024x1024


    dummy_continuous = torch.randn(batch_size, 10, input_size, input_size)
    dummy_categorical = torch.randint(0, 46, (batch_size, 1, input_size,
                                               input_size))

    dummy_features = {
        "continuous": dummy_continuous,
        "categorical": dummy_categorical
    }

    print("\nInput shapes:")
    print(f" Continuous:  {dummy_continuous.shape}")
    print(f" Categorical:  {dummy_categorical.shape}")

    output = model(dummy_features)
    print(f"Output type: {type(output)}")
    print(f"Output keys: {output.keys()}")
    print(f"Polygon output shape: {output['polygon'].shape}")
    print(f"PM2.5 output shape: {output['pm25'].shape}")

    # Verify outputs
    assert isinstance(output, dict), "Output should be a dictionary!"
    assert 'polygon' in output, "Missing 'polygon' output!"
    assert 'pm25' in output, "Missing 'pm25' output!"
    assert output['polygon'].shape == (batch_size, 1, input_size, input_size), (
        f"Polygon output shape mismatch! Got {output['polygon'].shape}"
    )
    assert output['pm25'].shape == (batch_size, 1, input_size, input_size), (
        f"PM2.5 output shape mismatch! Got {output['pm25'].shape}"
    )

    print("\n✓ Model test passed!")
