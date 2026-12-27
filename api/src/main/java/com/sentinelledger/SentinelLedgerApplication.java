package com.sentinelledger;

import com.sentinelledger.config.SentinelProperties;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

@SpringBootApplication
@EnableConfigurationProperties(SentinelProperties.class)
public class SentinelLedgerApplication {

    public static void main(String[] args) {
        SpringApplication.run(SentinelLedgerApplication.class, args);
    }
}
